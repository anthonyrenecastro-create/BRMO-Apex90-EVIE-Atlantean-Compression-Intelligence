// Apex90 native statistical compressor v2 (BRMO Apex90 / EVIE Atlantean).
//
// Single-file C++17, standard library only, deterministic, exact lossless.
// Original implementation for Axiom Zeta Innovations R&D; no third-party
// compressor code. See README.md and BENCHMARKS_NATIVE.md in this directory.
//
// Format v3 (v2 archives remain decodable; see below):
//   47-byte header: magic "APX9", version(3), model id, flags,
//                   original length (uint64 BE), SHA-256 of original.
//   Then blocks until original length is covered. Each block:
//     type byte (0 = stored, 1 = range-coded)
//     original length  (uint32 BE, > 0)
//     payload length   (uint32 BE)
//     payload bytes
//   Stored blocks carry raw bytes (incompressible fallback). Coded blocks
//   carry a flushed 32-bit range-coder stream. Predictor state persists
//   across blocks (stored bytes train the model identically on both sides);
//   match bit-models reset per block. No trailing bytes are allowed.
//
// Predictors: adaptive PPM-style order-0..3 contexts with PPM-C-like escape,
// interpolated context mixing (mixed2 / mixed3 / mixed), word-prefix and
// partial-byte contexts in the full mixed model, optional long-range match
// predictor with cost-aware gating (estimated literal bits vs token bits).
// Matched/stored bytes update predictor counts on both sides.
//
// Bounded context tables (v3): order-3 and word-prefix contexts live in
// fixed-capacity flat hash tables. When a table is full and a new context
// arrives, both sides deterministically renormalize (halve every count,
// drop zeroed entries/contexts) and, if still above half capacity, evict
// lowest-total contexts (ties broken by key) down to half capacity. The
// trigger and outcome depend only on the synchronized update sequence, so
// encoder and decoder prune identically. v3 context entries are kept
// symbol-sorted (binary-search updates); v2 used insertion order and
// unbounded tables, so v2 decoding keeps the legacy behavior selected by
// the version byte. Compression always writes v3.
//
// Streaming I/O: the CLI compresses/decompresses block by block. Only one
// block, its coded payload, a 1 MiB match/history window, and the bounded
// model are resident; input/output/archive are never held whole. Compress
// makes a hashing pass, an encoding pass, then a streaming decode-verify
// pass over the temporary archive before renaming it into place.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr char kMagic[4] = {'A', 'P', 'X', '9'};
constexpr uint8_t kVersion = 3;        // written by this build
constexpr uint8_t kLegacyVersion = 2;  // still decodable
constexpr size_t kHeaderSize = 47;
constexpr size_t kBlockHeaderSize = 9;
constexpr uint8_t kFlagMatch = 0x01;
constexpr uint8_t kKnownFlags = kFlagMatch;
constexpr int kEscape = 256;
constexpr uint32_t kMaxTotalFreq = 1u << 15;
constexpr uint32_t kRescaleAt = 1u << 14;
constexpr uint64_t kDefaultMaxOriginal = 512ull * 1024 * 1024;
constexpr uint32_t kMaxBlockOriginal = 64u * 1024 * 1024;
constexpr uint32_t kDefaultBlockSize = 1024 * 1024;
constexpr int kMatchMin = 4;
constexpr int kMatchMax = 258;
constexpr int kMatchWindow = 1 << 20;
constexpr int kMatchCandidates = 8;
// Bounded context tables (v3). Slot counts are powers of two; context caps
// keep load <= 0.75. Pruning renormalizes and evicts down to cap/2.
constexpr size_t kOrder3Slots = 1 << 16;
constexpr size_t kOrder3Cap = 49152;
constexpr size_t kWordSlots = 1 << 14;
constexpr size_t kWordCap = 12288;
constexpr size_t kOrder2Slots = 1 << 14;
constexpr size_t kOrder2Cap = 12288;
// Match gating estimates literal cost over at most this many leading bytes
// of a candidate match and extrapolates (encoder-only decision).
constexpr int kGateSampleBytes = 16;

enum ModelId : uint8_t {
  kOrder0 = 0,
  kOrder1 = 1,
  kOrder2 = 2,
  kMixed2 = 3,   // interpolated orders 2/1/0 (Python v0 "mixed" equivalent)
  kOrder3 = 4,
  kMixed3 = 5,   // interpolated orders 3/2/1/0
  kMixed = 6,    // mixed3 + word-prefix + partial-byte contexts
};

const char* ModelName(int id) {
  switch (id) {
    case kOrder0: return "order0";
    case kOrder1: return "order1";
    case kOrder2: return "order2";
    case kMixed2: return "mixed2";
    case kOrder3: return "order3";
    case kMixed3: return "mixed3";
    case kMixed: return "mixed";
    default: return "unknown";
  }
}
bool ModelFromName(const std::string& name, int* id) {
  for (int i = 0; i <= 6; ++i)
    if (name == ModelName(i)) { *id = i; return true; }
  return false;
}
bool IsMixed(int id) { return id == kMixed2 || id == kMixed3 || id == kMixed; }
int MaxOrder(int id) {
  switch (id) {
    case kOrder0: return 0;
    case kOrder1: return 1;
    case kOrder2: case kMixed2: return 2;
    default: return 3;
  }
}

struct ArchiveError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------- SHA-256
// Implemented from FIPS 180-4 (public specification), no vendored code.
class Sha256 {
 public:
  Sha256() { Reset(); }
  void Reset() {
    h_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    buf_len_ = 0;
    total_ = 0;
  }
  void Update(const uint8_t* data, size_t len) {
    total_ += len;
    while (len > 0) {
      size_t take = std::min(len, sizeof(buf_) - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take; data += take; len -= take;
      if (buf_len_ == sizeof(buf_)) { Compress(buf_); buf_len_ = 0; }
    }
  }
  std::array<uint8_t, 32> Finish() {
    uint64_t bits = total_ * 8;
    uint8_t pad = 0x80;
    UpdatePad(&pad, 1);
    uint8_t zero = 0;
    while (buf_len_ != 56) UpdatePad(&zero, 1);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = uint8_t(bits >> (56 - 8 * i));
    UpdatePad(lenbuf, 8);
    std::array<uint8_t, 32> out;
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) out[4 * i + j] = uint8_t(h_[i] >> (24 - 8 * j));
    return out;
  }

 private:
  void UpdatePad(const uint8_t* data, size_t len) {  // like Update, no total_
    while (len > 0) {
      size_t take = std::min(len, sizeof(buf_) - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take; data += take; len -= take;
      if (buf_len_ == sizeof(buf_)) { Compress(buf_); buf_len_ = 0; }
    }
  }
  static uint32_t Rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void Compress(const uint8_t* block) {
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16) |
             (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = Rotr(w[i-15], 7) ^ Rotr(w[i-15], 18) ^ (w[i-15] >> 3);
      uint32_t s1 = Rotr(w[i-2], 17) ^ Rotr(w[i-2], 19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = Rotr(e,6) ^ Rotr(e,11) ^ Rotr(e,25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = h + s1 + ch + k[i] + w[i];
      uint32_t s0 = Rotr(a,2) ^ Rotr(a,13) ^ Rotr(a,22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = s0 + maj;
      h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d;
    h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
  }
  std::array<uint32_t, 8> h_;
  uint8_t buf_[64];
  size_t buf_len_ = 0;
  uint64_t total_ = 0;
};

std::array<uint8_t, 32> Sha256Of(const uint8_t* data, size_t len) {
  Sha256 s; s.Update(data, len); return s.Finish();
}
std::string Hex(const uint8_t* data, size_t len) {
  static const char* digits = "0123456789abcdef";
  std::string out; out.reserve(2 * len);
  for (size_t i = 0; i < len; ++i) {
    out.push_back(digits[data[i] >> 4]); out.push_back(digits[data[i] & 15]);
  }
  return out;
}

// ------------------------------------------------------------ range coder
// 32-bit byte range (arithmetic) coder with carry-safe cache shifting,
// same scheme as the Python v0 prototype.
class RangeEncoder {
 public:
  void Encode(uint32_t cum, uint32_t freq, uint32_t total) {
    if (freq == 0 || cum + freq > total || total > kMaxTotalFreq)
      throw std::logic_error("invalid frequency interval");
    range_ /= total;
    low_ += uint64_t(cum) * range_;
    range_ *= freq;
    while (range_ < (1u << 24)) { range_ <<= 8; ShiftLow(); }
  }
  void EncodeBit(int bit, uint32_t prob_one_num, uint32_t den = 1u << 12) {
    if (bit) Encode(den - prob_one_num, prob_one_num, den);
    else Encode(0, den - prob_one_num, den);
  }
  std::vector<uint8_t> Flush() {
    for (int i = 0; i < 5; ++i) ShiftLow();
    return out_;
  }

 private:
  void ShiftLow() {
    if (low_ < 0xFF000000ull || (low_ >> 32)) {
      uint32_t carry = uint32_t(low_ >> 32);
      out_.push_back(uint8_t(cache_ + carry));
      uint8_t fill = uint8_t(0xFF + carry);
      for (uint32_t i = 1; i < cache_size_; ++i) out_.push_back(fill);
      cache_ = uint8_t(low_ >> 24);
      cache_size_ = 1;
    } else {
      ++cache_size_;
    }
    low_ = (low_ << 8) & 0xFFFFFFFFull;
  }
  uint64_t low_ = 0;
  uint32_t range_ = 0xFFFFFFFFu;  // 2^32-1 keeps shifts in 32 bits; see below
  uint32_t cache_ = 0;
  uint32_t cache_size_ = 1;
  std::vector<uint8_t> out_;
};
// Note: the Python prototype uses range = 2^32 exactly. Using 2^32-1 here
// is self-consistent (encoder/decoder agree) and keeps range_ in uint32.

class RangeDecoder {
 public:
  RangeDecoder(const uint8_t* data, size_t len) : data_(data), len_(len) {
    if (len < 5) throw ArchiveError("coded block payload too short");
    code_ = 0;
    for (int i = 0; i < 5; ++i) code_ = (code_ << 8) | data_[i];
    pos_ = 5;
  }
  uint32_t DecodeCum(uint32_t total) {
    range_ /= total;
    uint64_t cum = code_ / range_;
    return cum >= total ? total - 1 : uint32_t(cum);
  }
  void Update(uint32_t cum, uint32_t freq) {
    code_ -= uint64_t(cum) * range_;
    range_ *= freq;
    while (range_ < (1u << 24)) {
      uint8_t byte = pos_ < len_ ? data_[pos_] : 0;
      ++pos_;
      code_ = ((code_ << 8) | byte) & 0xFFFFFFFFull;
      range_ <<= 8;
    }
  }
  int DecodeBit(uint32_t prob_one_num, uint32_t den = 1u << 12) {
    uint32_t cum = DecodeCum(den);
    if (cum >= den - prob_one_num) { Update(den - prob_one_num, prob_one_num); return 1; }
    Update(0, den - prob_one_num);
    return 0;
  }
  size_t pos() const { return pos_; }

 private:
  const uint8_t* data_;
  size_t len_;
  size_t pos_ = 0;
  uint64_t code_ = 0;
  uint32_t range_ = 0xFFFFFFFFu;
};

// ------------------------------------------------------- adaptive bit model
struct BitModel {
  uint32_t c0 = 1, c1 = 1;
  uint32_t ProbOne() const {  // scaled by 2^12, clamped away from 0/den
    uint32_t p = (c1 << 12) / (c0 + c1);
    return std::min(std::max(p, 1u), (1u << 12) - 1);
  }
  void Update(int bit) {
    if (bit) ++c1; else ++c0;
    if (c0 + c1 >= (1u << 12)) { c0 = (c0 + 1) >> 1; c1 = (c1 + 1) >> 1; }
  }
};

class BitCoder {
 public:
  void EncodeBit(RangeEncoder& enc, uint32_t ctx, int bit) {
    BitModel& m = models_[ctx];
    enc.EncodeBit(bit, m.ProbOne());
    m.Update(bit);
  }
  int DecodeBit(RangeDecoder& dec, uint32_t ctx) {
    BitModel& m = models_[ctx];
    int bit = dec.DecodeBit(m.ProbOne());
    m.Update(bit);
    return bit;
  }
  double FlagProbOne() { return models_[0].ProbOne() / 4096.0; }
  // Elias gamma for value >= 1; field selects the context family.
  void EncodeGamma(RangeEncoder& enc, uint32_t field, uint32_t value) {
    int bits = 0;
    for (uint32_t v = value; v; v >>= 1) ++bits;  // value >= 1
    for (int i = 0; i < bits - 1; ++i) EncodeBit(enc, field + i, 0);
    EncodeBit(enc, field + (bits - 1), 1);
    for (int i = bits - 2; i >= 0; --i)
      EncodeBit(enc, field + 64 + i, int((value >> i) & 1));
  }
  uint32_t DecodeGamma(RangeDecoder& dec, uint32_t field, uint32_t max_value) {
    int zeros = 0;
    while (DecodeBit(dec, field + zeros) == 0) {
      if (++zeros > 31) throw ArchiveError("gamma code too large");
    }
    uint32_t value = 1;
    for (int i = zeros - 1; i >= 0; --i)
      value = (value << 1) | uint32_t(DecodeBit(dec, field + 64 + i));
    if (value > max_value) throw ArchiveError("gamma value out of range");
    return value;
  }

 private:
  // Context ids stay below 4096 (flag 0, length gamma 1000.., distance
  // gamma 2000..), so models are direct-indexed.
  std::array<BitModel, 4096> models_{};
};
// Context ids: 0 = match flag, 1000.. = match length gamma, 2000.. = distance.

// ------------------------------------------------------------ context model
// Sparse symbol counts with small-buffer storage: most high-order contexts
// hold only a few symbols, so the first kInline entries live inside the
// Context object and no heap allocation occurs. v3 keeps entries sorted by
// symbol (binary-search add/lookup); legacy v2 kept insertion order, which
// the PPM interval mapping depends on, so the order is a model parameter.
class Context {
 public:
  struct Entry {
    uint8_t sym = 0;
    uint16_t count = 0;
  };
  uint32_t total = 0;

  int Distinct() const { return size_; }
  Entry At(int i) const {
    return i < kInline ? inline_[i] : overflow_[i - kInline];
  }
  template <typename F>
  void ForEach(F&& f) const {
    int n = size_ < kInline ? size_ : kInline;
    for (int i = 0; i < n; ++i) f(inline_[i]);
    for (int i = kInline; i < size_; ++i) f(overflow_[i - kInline]);
  }
  ~Context() { delete[] overflow_; }
  Context() = default;
  Context(const Context& other) { CopyFrom(other); }
  Context& operator=(const Context& other) {
    if (this != &other) { delete[] overflow_; overflow_ = nullptr;
      overflow_cap_ = 0; CopyFrom(other); }
    return *this;
  }
  Context(Context&& other) noexcept
      : total(other.total), overflow_(other.overflow_),
        size_(other.size_), overflow_cap_(other.overflow_cap_) {
    for (int i = 0; i < kInline; ++i) inline_[i] = other.inline_[i];
    other.overflow_ = nullptr; other.size_ = 0; other.total = 0;
    other.overflow_cap_ = 0;
  }
  Context& operator=(Context&& other) noexcept {
    if (this != &other) {
      delete[] overflow_;
      total = other.total; overflow_ = other.overflow_;
      size_ = other.size_; overflow_cap_ = other.overflow_cap_;
      for (int i = 0; i < kInline; ++i) inline_[i] = other.inline_[i];
      other.overflow_ = nullptr; other.size_ = 0; other.total = 0;
      other.overflow_cap_ = 0;
    }
    return *this;
  }
  uint32_t CountOf(int sym, bool sorted) const {
    int i = Find(sym, sorted);
    return i < 0 ? 0 : At(i).count;
  }
  void Add(int sym, bool sorted) {
    int i = Find(sym, sorted);
    if (i >= 0) {
      Entry& e = MutableAt(i);
      ++e.count;
      ++total;
      RescaleIfNeeded();
      return;
    }
    int at = sorted ? LowerBound(sym) : size_;
    InsertAt(at, Entry{uint8_t(sym), 1});
    ++total;
    RescaleIfNeeded();
  }
  // Renormalization for table pruning: halve every count, dropping
  // entries that reach zero. Returns the new total (0 = context dead).
  uint32_t RenormalizeDrop() {
    int write = 0;
    total = 0;
    for (int i = 0; i < size_; ++i) {
      Entry e = At(i);
      e.count = uint16_t(e.count >> 1);
      if (e.count == 0) continue;
      MutableAt(write++) = e;
      total += e.count;
    }
    size_ = write;
    return total;
  }

 private:
  static constexpr int kInline = 4;
  int LowerBound(int sym) const {
    int lo = 0, hi = size_;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (At(mid).sym < sym) lo = mid + 1; else hi = mid;
    }
    return lo;
  }
  int Find(int sym, bool sorted) const {
    if (sorted) {
      int i = LowerBound(sym);
      return (i < size_ && At(i).sym == sym) ? i : -1;
    }
    for (int i = 0; i < size_; ++i)
      if (At(i).sym == sym) return i;
    return -1;
  }
  Entry& MutableAt(int i) {
    return i < kInline ? inline_[i] : overflow_[i - kInline];
  }
  void InsertAt(int at, Entry e) {
    if (size_ >= kInline && size_ - kInline >= overflow_cap_) {
      int new_cap = overflow_cap_ ? overflow_cap_ * 2 : 4;
      Entry* grown = new Entry[new_cap];
      for (int i = 0; i < size_ - kInline; ++i) grown[i] = overflow_[i];
      delete[] overflow_;
      overflow_ = grown;
      overflow_cap_ = uint16_t(new_cap);
    }
    for (int i = size_; i > at; --i) MutableAt(i) = MutableAt(i - 1);
    MutableAt(at) = e;
    ++size_;
  }
  void CopyFrom(const Context& other) {
    total = other.total;
    size_ = other.size_;
    for (int i = 0; i < kInline; ++i) inline_[i] = other.inline_[i];
    overflow_ = nullptr;
    overflow_cap_ = 0;
    if (size_ > kInline) {
      overflow_cap_ = uint16_t(size_ - kInline);
      overflow_ = new Entry[overflow_cap_];
      for (int i = 0; i < size_ - kInline; ++i)
        overflow_[i] = other.overflow_[i];
    }
  }
  void RescaleIfNeeded() {
    if (total < kRescaleAt) return;
    total = 0;
    for (int i = 0; i < size_; ++i) {
      Entry& e = MutableAt(i);
      e.count = uint16_t((e.count + 1) >> 1);
      total += e.count;
    }
  }
  Entry inline_[kInline];
  Entry* overflow_ = nullptr;
  uint16_t size_ = 0;
  uint16_t overflow_cap_ = 0;
};

bool IsAlpha(uint8_t b) {
  return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b >= 0x80;
}

// Flat open-addressing context table (linear probing). Bounded mode (v3)
// has a fixed slot count and context cap; inserting past the cap first
// renormalizes/prunes deterministically. Legacy mode (v2 decode) grows by
// rehashing and never prunes, reproducing the unbounded v2 model.
class ContextTable {
 public:
  ContextTable(size_t slots, size_t cap, bool bounded)
      : slots_(slots), cap_(cap), bounded_(bounded) {}
  size_t size() const { return size_; }
  size_t prune_events() const { return prune_events_; }
  uint64_t contexts_evicted() const { return evicted_; }

  const Context* Find(uint64_t key) const {
    uint64_t stored = key | kOccupiedBit;
    size_t mask = slots_.size() - 1;
    size_t i = Hash(key) & mask;
    while (slots_[i].key != 0) {
      if (slots_[i].key == stored) return &slots_[i].ctx;
      i = (i + 1) & mask;
    }
    return nullptr;
  }
  Context* GetOrCreate(uint64_t key) {
    if (const Context* found = Find(key))
      return const_cast<Context*>(found);
    if (bounded_) {
      if (size_ >= cap_) Prune();
    } else if ((size_ + 1) * 10 > slots_.size() * 7) {
      Rehash(slots_.size() * 2);
    }
    size_t mask = slots_.size() - 1;
    size_t i = Hash(key) & mask;
    while (slots_[i].key != 0) i = (i + 1) & mask;
    slots_[i].key = key | kOccupiedBit;
    slots_[i].ctx = Context();
    ++size_;
    return &slots_[i].ctx;
  }

 private:
  // Occupancy is packed into the key's top bit (stored key 0 = empty).
  // Word hashes differing only in that bit merge into one context, which
  // is harmless: both sides hash identically and reconstruction is exact.
  static constexpr uint64_t kOccupiedBit = 1ull << 63;
  struct Slot {
    uint64_t key = 0;
    Context ctx;
  };
  static uint64_t Hash(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
  void Rehash(size_t new_slots) {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(new_slots, Slot());
    size_t mask = new_slots - 1;
    for (auto& s : old) {
      if (s.key == 0) continue;
      size_t i = Hash(s.key & ~kOccupiedBit) & mask;
      while (slots_[i].key != 0) i = (i + 1) & mask;
      slots_[i].key = s.key;
      slots_[i].ctx = std::move(s.ctx);
    }
  }
  // Deterministic renormalization + pruning. Halve all counts (dropping
  // zeroed entries); contexts left empty die. If the table is still above
  // half capacity, evict lowest-total contexts (tie-break: smaller key
  // first) down to half capacity. Finally rebuild to restore probe chains.
  // Depends only on table contents, which are identical on both sides.
  void Prune() {
    ++prune_events_;
    for (auto& s : slots_) {
      if (s.key == 0) continue;
      if (s.ctx.RenormalizeDrop() == 0) {
        s.key = 0;
        s.ctx = Context();
        --size_;
        ++evicted_;
      }
    }
    size_t target = cap_ / 2;
    if (size_ > target) {
      std::vector<std::pair<uint32_t, uint64_t>> ranked;
      ranked.reserve(size_);
      for (auto& s : slots_)
        if (s.key != 0) ranked.emplace_back(s.ctx.total, s.key);
      std::sort(ranked.begin(), ranked.end());
      size_t kill = size_ - target;
      // Keys are unique, so the kill set is exactly the first `kill`
      // (total, key) pairs; mark via a sorted key list + binary search.
      std::vector<uint64_t> kill_keys;
      kill_keys.reserve(kill);
      for (size_t i = 0; i < kill; ++i) kill_keys.push_back(ranked[i].second);
      std::sort(kill_keys.begin(), kill_keys.end());
      for (auto& s : slots_) {
        if (s.key != 0 &&
            std::binary_search(kill_keys.begin(), kill_keys.end(), s.key)) {
          s.key = 0;
          s.ctx = Context();
          --size_;
          ++evicted_;
        }
      }
    }
    Rehash(slots_.size());
  }
  std::vector<Slot> slots_;
  size_t size_ = 0;
  size_t cap_;
  bool bounded_;
  size_t prune_events_ = 0;
  uint64_t evicted_ = 0;
};

class Model {
 public:
  Model(int model_id, bool bounded)
      : id_(model_id), max_order_(MaxOrder(model_id)), bounded_(bounded),
        sorted_(bounded),
        partial_(model_id == kMixed ? 4096 : 0),
        order2_(max_order_ >= 2 ? kOrder2Slots : 16, kOrder2Cap, bounded),
        order3_(max_order_ >= 3 ? kOrder3Slots : 16, kOrder3Cap, bounded),
        word_(model_id == kMixed ? kWordSlots : 16, kWordCap, bounded) {}
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  size_t Order3Contexts() const { return order3_.size(); }
  size_t WordContexts() const { return word_.size(); }
  size_t Order2Contexts() const { return order2_.size(); }
  size_t PruneEvents() const {
    return order2_.prune_events() + order3_.prune_events() +
           word_.prune_events();
  }
  uint64_t ContextsEvicted() const {
    return order2_.contexts_evicted() + order3_.contexts_evicted() +
           word_.contexts_evicted();
  }
  bool sorted() const { return sorted_; }

  // Contexts predicting the byte at hist[pos], lowest level first.
  // Levels: order0, order1, [partial, word], order2, order3 as configured.
  // Empty (never-updated or fully renormalized) contexts read as nullptr.
  int Levels(const uint8_t* hist, size_t pos,
             std::array<const Context*, 8>& out) const {
    int n = 0;
    out[n++] = &order0_;
    if (max_order_ >= 1) out[n++] = Present(&order1_[Prev(hist, pos, 1)]);
    if (id_ == kMixed) {
      out[n++] = Present(
          &partial_[(Prev(hist, pos, 1) << 4) | (Prev(hist, pos, 2) >> 4)]);
      out[n++] = WordContext(hist, pos, false);
    }
    if (max_order_ >= 2)
      out[n++] = Present(order2_.Find(Order2Key(hist, pos)));
    if (max_order_ >= 3) out[n++] = Present(order3_.Find(Order3Key(hist, pos)));
    return n;
  }

  // Pure PPM context for a specific order (nullptr if unseen/empty).
  const Context* OrderContext(const uint8_t* hist, size_t pos, int order) const {
    switch (order) {
      case 0: return &order0_;
      case 1: return Present(&order1_[Prev(hist, pos, 1)]);
      case 2: return Present(order2_.Find(Order2Key(hist, pos)));
      default: return Present(order3_.Find(Order3Key(hist, pos)));
    }
  }

  void Update(const uint8_t* hist, size_t pos, int sym) {
    order0_.Add(sym, sorted_);
    if (max_order_ >= 1) order1_[Prev(hist, pos, 1)].Add(sym, sorted_);
    if (id_ == kMixed) {
      partial_[(Prev(hist, pos, 1) << 4) | (Prev(hist, pos, 2) >> 4)]
          .Add(sym, sorted_);
      Context* w = const_cast<Context*>(WordContext(hist, pos, true));
      if (w) w->Add(sym, sorted_);
    }
    if (max_order_ >= 2)
      order2_.GetOrCreate(Order2Key(hist, pos))->Add(sym, sorted_);
    if (max_order_ >= 3) order3_.GetOrCreate(Order3Key(hist, pos))->Add(sym, sorted_);
  }

  // Interpolated mixed distribution quantized to frequencies.
  // P_level(x) = (count(x) + esc * P_lower(x)) / (total + esc), esc = distinct,
  // P_below_order0 = uniform. Fixed-point: probabilities scaled by 2^24,
  // represented sparsely as base + per-symbol increments. Deterministic.
  // Fills freqs[0..255] (untouched symbols share the base frequency) and
  // returns the total frequency.
  uint32_t MixedFrequencies(const uint8_t* hist, size_t pos,
                            std::array<uint32_t, 256>& freqs) const {
    constexpr uint32_t kScale = 1u << 24;
    touched_.clear();
    if (++stamp_ == INT32_MAX) { seen_stamp_.fill(0); stamp_ = 1; }
    std::array<const Context*, 8> levels;
    int nlevels = Levels(hist, pos, levels);
    // Unroll the interpolation P_l = a_l*empirical_l + (1-a_l)*P_{l-1},
    // a_l = total/(total+esc), into per-level weights
    // W_l = a_l * prod_{k>l}(1-a_k) plus a uniform remainder. This is the
    // same distribution as the recurrence (up to fixed-point rounding,
    // identical on both sides) but needs one pass over context entries
    // instead of rescaling every touched symbol at every level.
    std::array<uint32_t, 8> weight{};
    uint32_t remaining = kScale;
    for (int li = nlevels - 1; li >= 0; --li) {
      const Context* cc = levels[li];
      if (!cc || cc->total == 0) { weight[li] = 0; continue; }
      uint32_t esc = uint32_t(cc->Distinct());
      uint32_t a = uint32_t((uint64_t(cc->total) << 24) / (cc->total + esc));
      weight[li] = uint32_t((uint64_t(remaining) * a) >> 24);
      remaining = uint32_t((uint64_t(remaining) * (kScale - a)) >> 24);
    }
    uint32_t base = remaining / 256;  // uniform remainder per symbol
    for (int li = 0; li < nlevels; ++li) {
      const Context* cc = levels[li];
      if (!cc || cc->total == 0 || weight[li] == 0) continue;
      // inc contribution per count: W_l * count / total (2^24 scale).
      uint64_t coeff = (uint64_t(weight[li]) << 16) / cc->total;
      cc->ForEach([&](Context::Entry e) {
        if (seen_stamp_[e.sym] != stamp_) {
          seen_stamp_[e.sym] = stamp_;
          touched_.push_back(e.sym);
          inc_[e.sym] = 0;
        }
        inc_[e.sym] += uint32_t((uint64_t(e.count) * coeff) >> 16);
      });
    }
    uint32_t base_freq = (base + 512) >> 10;  // base * 2^14 / 2^24, rounded
    if (base_freq == 0) base_freq = 1;
    freqs.fill(base_freq);
    uint32_t total = 256 * base_freq;
    for (int sym : touched_) {
      uint32_t f = (base + inc_[sym] + 512) >> 10;
      if (f == 0) f = 1;
      freqs[sym] = f;
      total += f - base_freq;
    }
    return total;
  }

  // Estimated P(sym) for match gating (encoder cost model only; never
  // affects decoder synchronization). Full mixed interpolation except the
  // word-prefix level, whose hash lookup over a candidate span dominated
  // gating cost on repetitive/XML data; the word level's marginal effect
  // on the estimate is negligible.
  double SymbolProb(const uint8_t* hist, size_t pos, int sym) const {
    double p = 1.0 / 256.0;
    auto apply = [&](const Context* cc) {
      if (!cc || cc->total == 0) return;
      double esc = double(cc->Distinct());
      p = (cc->CountOf(sym, sorted_) + esc * p) / (cc->total + esc);
    };
    if (id_ == kMixed)
      apply(&partial_[(Prev(hist, pos, 1) << 4) | (Prev(hist, pos, 2) >> 4)]);
    if (max_order_ >= 2) apply(order2_.Find(Order2Key(hist, pos)));
    if (max_order_ >= 3) apply(order3_.Find(Order3Key(hist, pos)));
    return p;
  }

 private:
  static uint8_t Prev(const uint8_t* hist, size_t pos, size_t back) {
    return pos >= back ? hist[pos - back] : 0;
  }
  static const Context* Present(const Context* c) {
    return (c && c->total > 0) ? c : nullptr;
  }
  static uint64_t Order2Key(const uint8_t* hist, size_t pos) {
    return (uint64_t(Prev(hist, pos, 2)) << 8) | Prev(hist, pos, 1);
  }
  static uint64_t Order3Key(const uint8_t* hist, size_t pos) {
    return (uint64_t(Prev(hist, pos, 3)) << 16) |
           (uint64_t(Prev(hist, pos, 2)) << 8) | Prev(hist, pos, 1);
  }
  // Current-word-prefix context: up to 12 preceding alphabetic bytes,
  // lowercased. Empty prefix -> no context (nullptr, level skipped).
  const Context* WordContext(const uint8_t* hist, size_t pos, bool create) const {
    if (pos == 0 || !IsAlpha(hist[pos - 1])) return nullptr;
    uint64_t hash = 1469598103934665603ull;  // FNV-1a offset basis
    size_t start = pos;
    while (start > 0 && pos - start < 12 && IsAlpha(hist[start - 1])) --start;
    for (size_t i = start; i < pos; ++i) {
      uint8_t b = hist[i];
      if (b >= 'A' && b <= 'Z') b = uint8_t(b + 32);
      hash ^= b;
      hash *= 1099511628211ull;
    }
    hash ^= (pos - start);
    if (!create) return Present(word_.Find(hash));
    return word_.GetOrCreate(hash);
  }

  int id_;
  int max_order_;
  bool bounded_;
  bool sorted_;
  Context order0_;
  std::array<Context, 256> order1_{};
  std::vector<Context> partial_;  // mixed model only
  mutable ContextTable order2_;
  mutable ContextTable order3_;
  mutable ContextTable word_;
  mutable std::array<uint32_t, 256> inc_{};
  mutable std::array<int32_t, 256> seen_stamp_{};
  mutable int32_t stamp_ = 0;
  mutable std::vector<int> touched_;
};

// PPM interval for symbol (0..255) or kEscape in one context.
// Returns false if the symbol has zero frequency here (must escape first).
bool PpmInterval(const Context* cc, int symbol,
                 uint32_t* cum, uint32_t* freq, uint32_t* total) {
  if (!cc || cc->total == 0) {
    if (symbol == kEscape) { *cum = 0; *freq = 1; *total = 1; return true; }
    return false;
  }
  *total = cc->total + uint32_t(uint32_t(cc->Distinct()));
  if (symbol == kEscape) {
    *cum = cc->total; *freq = uint32_t(uint32_t(cc->Distinct())); return true;
  }
  uint32_t acc = 0;
  for (int i = 0; i < cc->Distinct(); ++i) {
    Context::Entry e = cc->At(i);
    if (e.sym == symbol) { *cum = acc; *freq = e.count; return true; }
    acc += e.count;
  }
  return false;
}
// Inverse: symbol whose interval contains cum (entry order, then escape).
int PpmSymbolAt(const Context* cc, uint32_t cum, uint32_t* start, uint32_t* freq) {
  if (!cc || cc->total == 0) { *start = 0; *freq = 1; return kEscape; }
  if (cum >= cc->total) {
    *start = cc->total; *freq = uint32_t(uint32_t(cc->Distinct())); return kEscape;
  }
  uint32_t acc = 0;
  for (int i = 0; i < cc->Distinct(); ++i) {
    Context::Entry e = cc->At(i);
    if (cum < acc + e.count) { *start = acc; *freq = e.count; return e.sym; }
    acc += e.count;
  }
  throw ArchiveError("cumulative frequency out of range");  // unreachable
}

void EncodeLiteral(RangeEncoder& enc, Model& model, int model_id,
                   const uint8_t* hist, size_t pos, int symbol) {
  if (IsMixed(model_id)) {
    std::array<uint32_t, 256> freqs;
    uint32_t total = model.MixedFrequencies(hist, pos, freqs);
    uint32_t cum = 0;
    for (int s = 0; s < symbol; ++s) cum += freqs[s];
    enc.Encode(cum, freqs[symbol], total);
  } else {
    for (int order = model_id == kOrder3 ? 3 : model_id; order >= 0; --order) {
      const Context* cc = model.OrderContext(hist, pos, order);
      uint32_t cum, freq, total;
      if (PpmInterval(cc, symbol, &cum, &freq, &total)) {
        enc.Encode(cum, freq, total);
        model.Update(hist, pos, symbol);
        return;
      }
      PpmInterval(cc, kEscape, &cum, &freq, &total);
      enc.Encode(cum, freq, total);
    }
    enc.Encode(uint32_t(symbol), 1, 256);  // order -1: uniform
  }
  model.Update(hist, pos, symbol);
}

int DecodeLiteral(RangeDecoder& dec, Model& model, int model_id,
                  const uint8_t* hist, size_t pos) {
  int symbol = -1;
  if (IsMixed(model_id)) {
    std::array<uint32_t, 256> freqs;
    uint32_t total = model.MixedFrequencies(hist, pos, freqs);
    uint32_t cum = dec.DecodeCum(total);
    uint32_t acc = 0;
    symbol = 255;
    for (int s = 0; s < 256; ++s) {
      if (cum < acc + freqs[s]) { symbol = s; break; }
      acc += freqs[s];
    }
    dec.Update(acc, freqs[symbol]);
  } else {
    for (int order = model_id == kOrder3 ? 3 : model_id; order >= 0; --order) {
      const Context* cc = model.OrderContext(hist, pos, order);
      uint32_t total = (!cc || cc->total == 0)
          ? 1 : cc->total + uint32_t(uint32_t(cc->Distinct()));
      uint32_t cum = dec.DecodeCum(total);
      uint32_t start, freq;
      int sym = PpmSymbolAt(cc, cum, &start, &freq);
      dec.Update(start, freq);
      if (sym != kEscape) { symbol = sym; break; }
    }
    if (symbol < 0) {
      uint32_t cum = dec.DecodeCum(256);
      dec.Update(cum, 1);
      symbol = int(cum);
    }
  }
  model.Update(hist, pos, symbol);
  return symbol;
}

// ------------------------------------------------------------- match finder
class MatchFinder {
 public:
  explicit MatchFinder(const uint8_t* data, size_t n) : data_(data), n_(n) {
    head_.assign(1 << 18, -1);
    prev_.assign(n, -1);
  }
  void Insert(size_t pos) {
    if (pos + kMatchMin > n_) return;
    uint32_t h = Hash(data_ + pos);
    prev_[pos] = head_[h];
    head_[h] = int32_t(pos);
  }
  // Best (length, distance) at pos, length capped at max_len; (0,0) if none.
  std::pair<int, int> Find(size_t pos, int max_len) const {
    if (pos + kMatchMin > n_ || max_len < kMatchMin) return {0, 0};
    max_len = std::min(max_len, kMatchMax);
    int best_len = 0, best_dist = 0, checked = 0;
    for (int32_t cand = head_[Hash(data_ + pos)]; cand >= 0; cand = prev_[cand]) {
      size_t dist = pos - size_t(cand);
      if (dist > size_t(kMatchWindow)) break;
      if (dist == 0) continue;
      // Quick reject: a candidate that cannot beat the current best length
      // differs at offset best_len (classic lazy-match filter). This keeps
      // repetitive/XML inputs from extending every chain candidate.
      if (best_len >= kMatchMin && best_len < max_len &&
          data_[cand + best_len] != data_[pos + best_len])
        continue;
      // Hash collisions are possible: verify the first kMatchMin bytes.
      if (std::memcmp(data_ + cand, data_ + pos, kMatchMin) != 0) continue;
      int length = MatchLength(cand, pos, max_len);
      if (length > best_len) {
        best_len = length; best_dist = int(dist);
        if (best_len >= max_len) break;
      }
      if (++checked >= kMatchCandidates) break;
    }
    return {best_len, best_dist};
  }

 private:
  // Match length at cand vs pos, capped at max_len (first kMatchMin bytes
  // already verified by caller). 8-byte compares where little-endian.
  int MatchLength(size_t cand, size_t pos, int max_len) const {
    int length = kMatchMin;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (length + 8 <= max_len) {
      uint64_t a, b;
      std::memcpy(&a, data_ + cand + length, 8);
      std::memcpy(&b, data_ + pos + length, 8);
      uint64_t diff = a ^ b;
      if (diff) return length + (__builtin_ctzll(diff) >> 3);
      length += 8;
    }
#endif
    while (length < max_len && data_[cand + length] == data_[pos + length])
      ++length;
    return length;
  }
  static uint32_t Hash(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> 14;  // 18 bits
  }
  const uint8_t* data_;
  size_t n_;
  std::vector<int32_t> head_;
  std::vector<int32_t> prev_;
};

double GammaBits(uint32_t value) {  // Elias gamma code length (upper bound;
  int bits = 0;                     // adaptive bit models usually do better)
  while ((1u << bits) <= value) ++bits;
  return 2.0 * (bits - 1) + 1.0;
}

// ------------------------------------------------------------ archive codec
void PutU32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = 3; i >= 0; --i) out.push_back(uint8_t(v >> (8 * i)));
}
void PutU64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 7; i >= 0; --i) out.push_back(uint8_t(v >> (8 * i)));
}
uint32_t GetU32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
         (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
uint64_t GetU64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
  return v;
}

struct Header {
  int version;
  int model_id;
  uint8_t flags;
  uint64_t length;
  std::array<uint8_t, 32> digest;
};

Header ParseHeader(const uint8_t* data, size_t len) {
  if (len < kHeaderSize) throw ArchiveError("archive shorter than header");
  if (std::memcmp(data, kMagic, 4) != 0) throw ArchiveError("bad magic");
  if (data[4] != kVersion && data[4] != kLegacyVersion)
    throw ArchiveError("unsupported version " + std::to_string(data[4]));
  Header h;
  h.version = data[4];
  h.model_id = data[5];
  if (h.model_id > 6) throw ArchiveError("unknown model id " + std::to_string(h.model_id));
  h.flags = data[6];
  if (h.flags & ~kKnownFlags) throw ArchiveError("unknown flags");
  h.length = GetU64(data + 7);
  std::memcpy(h.digest.data(), data + 15, 32);
  return h;
}

struct CodecStats {
  size_t order2_contexts = 0;
  size_t order3_contexts = 0;
  size_t word_contexts = 0;
  size_t prune_events = 0;
  uint64_t contexts_evicted = 0;
  int blocks = 0;
  int stored_blocks = 0;
};

CodecStats StatsOf(const Model& model, int blocks, int stored_blocks) {
  CodecStats s;
  s.order2_contexts = model.Order2Contexts();
  s.order3_contexts = model.Order3Contexts();
  s.word_contexts = model.WordContexts();
  s.prune_events = model.PruneEvents();
  s.contexts_evicted = model.ContextsEvicted();
  s.blocks = blocks;
  s.stored_blocks = stored_blocks;
  return s;
}

// Trial-encode buf[block_start, block_end). buf may carry up to a match
// window of history before block_start. Returns true if the block should
// be stored raw (coded payload not smaller); payload is set either way
// only for coded blocks. Model state advances over the block identically
// for stored and coded outcomes, matching the decoder.
bool EncodeBlock(Model& model, int model_id, bool use_match,
                 const uint8_t* buf, size_t block_start, size_t block_end,
                 std::vector<uint8_t>* payload) {
  std::unique_ptr<MatchFinder> finder;
  if (use_match) {
    finder.reset(new MatchFinder(buf, block_end));
    size_t hist_begin =
        block_start > size_t(kMatchWindow) ? block_start - kMatchWindow : 0;
    for (size_t p = hist_begin; p < block_start; ++p) finder->Insert(p);
  }
  BitCoder bits;  // match bit-models reset per block (both sides)
  RangeEncoder enc;
  size_t pos = block_start;
  while (pos < block_end) {
    int length = 0, distance = 0;
    if (finder) {
      auto m = finder->Find(pos, int(block_end - pos));
      length = m.first; distance = m.second;
      if (length >= kMatchMin) {
        // Cost-aware gating: accept only if estimated token bits beat
        // estimated literal bits (including per-literal flag bits).
        // Literal cost is sampled over the leading bytes and extrapolated
        // to the full match; evaluating all (up to 258) positions under
        // the mixed model dominated compress time on repetitive/XML data.
        // Gating is an encoder-only decision, so sampling cannot desync
        // the decoder.
        double p_flag = bits.FlagProbOne();
        double token_bits = -std::log2(std::max(p_flag, 1e-9)) +
            GammaBits(uint32_t(length - (kMatchMin - 1))) +
            GammaBits(uint32_t(distance));
        double flag0_bits = -std::log2(std::max(1.0 - p_flag, 1e-9));
        int sample = std::min(length, kGateSampleBytes);
        double sampled_bits = 0.0;
        for (int i = 0; i < sample; ++i) {
          double p = model.SymbolProb(buf, pos + i, buf[pos + i]);
          sampled_bits += flag0_bits - std::log2(std::max(p, 1e-12));
          if (sampled_bits > token_bits + 1.0) break;  // early accept
        }
        double literal_bits = sampled_bits * double(length) / double(sample);
        if (token_bits + 1.0 >= literal_bits) length = 0;  // reject match
      }
    }
    if (finder && length >= kMatchMin) {
      bits.EncodeBit(enc, 0, 1);
      bits.EncodeGamma(enc, 1000, uint32_t(length - (kMatchMin - 1)));
      bits.EncodeGamma(enc, 2000, uint32_t(distance));
      for (int i = 0; i < length; ++i) {
        finder->Insert(pos + i);
        model.Update(buf, pos + i, buf[pos + i]);
      }
      pos += length;
    } else {
      if (finder) {
        bits.EncodeBit(enc, 0, 0);
        finder->Insert(pos);
      }
      EncodeLiteral(enc, model, model_id, buf, pos, buf[pos]);
      ++pos;
    }
  }
  *payload = enc.Flush();
  return payload->size() >= block_end - block_start;
}

// Decode one block, appending to buf (which carries history before the
// block). Throws ArchiveError on any malformed payload.
void DecodeBlock(Model& model, int model_id, bool use_match, uint8_t type,
                 const uint8_t* payload, size_t payload_len,
                 std::vector<uint8_t>& buf, size_t block_len) {
  size_t block_target = buf.size() + block_len;
  if (type == 0) {
    if (payload_len != block_len)
      throw ArchiveError("stored block length mismatch");
    for (size_t i = 0; i < block_len; ++i) {
      model.Update(buf.data(), buf.size(), payload[i]);
      buf.push_back(payload[i]);
    }
    return;
  }
  BitCoder bits;
  RangeDecoder dec(payload, payload_len);
  while (buf.size() < block_target) {
    if (use_match && bits.DecodeBit(dec, 0) == 1) {
      int mlen = int(bits.DecodeGamma(dec, 1000, kMatchMax - (kMatchMin - 1))) +
                 (kMatchMin - 1);
      uint32_t dist = bits.DecodeGamma(dec, 2000, kMatchWindow);
      if (dist == 0 || dist > buf.size())
        throw ArchiveError("match distance beyond start of output");
      if (buf.size() + mlen > block_target)
        throw ArchiveError("match overruns block length");
      size_t start = buf.size() - dist;
      for (int i = 0; i < mlen; ++i) {
        uint8_t byte = buf[start + i];
        model.Update(buf.data(), buf.size(), byte);
        buf.push_back(byte);
      }
    } else {
      int sym = DecodeLiteral(dec, model, model_id, buf.data(), buf.size());
      buf.push_back(uint8_t(sym));
    }
  }
}

// Keep only the last match-window of history in buf.
void TrimHistory(std::vector<uint8_t>& buf) {
  if (buf.size() > size_t(kMatchWindow))
    buf.erase(buf.begin(), buf.begin() + (buf.size() - kMatchWindow));
}

// In-memory codec (selftest and small inputs). CLI paths stream instead.
std::vector<uint8_t> Compress(const uint8_t* data, size_t n, int model_id,
                              bool use_match, uint32_t block_size,
                              CodecStats* stats = nullptr) {
  Model model(model_id, /*bounded=*/true);
  std::vector<uint8_t> archive;
  archive.insert(archive.end(), kMagic, kMagic + 4);
  archive.push_back(kVersion);
  archive.push_back(uint8_t(model_id));
  archive.push_back(use_match ? kFlagMatch : 0);
  PutU64(archive, n);
  auto digest = Sha256Of(data, n);
  archive.insert(archive.end(), digest.begin(), digest.end());
  int blocks = 0, stored_blocks = 0;
  size_t block_start = 0;
  while (block_start < n) {
    size_t block_end = std::min(n, block_start + block_size);
    std::vector<uint8_t> payload;
    bool stored = EncodeBlock(model, model_id, use_match, data, block_start,
                              block_end, &payload);
    ++blocks;
    if (stored) ++stored_blocks;
    archive.push_back(stored ? 0 : 1);
    PutU32(archive, uint32_t(block_end - block_start));
    PutU32(archive, uint32_t(stored ? block_end - block_start
                                    : payload.size()));
    if (stored) archive.insert(archive.end(), data + block_start,
                               data + block_end);
    else archive.insert(archive.end(), payload.begin(), payload.end());
    block_start = block_end;
  }
  if (stats) *stats = StatsOf(model, blocks, stored_blocks);
  return archive;
}

std::vector<uint8_t> Decompress(const uint8_t* archive, size_t len,
                                uint64_t max_original,
                                CodecStats* stats = nullptr) {
  Header h = ParseHeader(archive, len);
  if (h.length > max_original)
    throw ArchiveError("declared original length exceeds cap");
  bool use_match = h.flags & kFlagMatch;
  Model model(h.model_id, /*bounded=*/h.version == kVersion);
  std::vector<uint8_t> out;
  out.reserve(size_t(std::min<uint64_t>(h.length, 1ull << 26)));
  std::vector<uint8_t> buf;  // history window + current block
  size_t pos = kHeaderSize;
  int blocks = 0, stored_blocks = 0;
  while (out.size() < h.length) {
    if (len - pos < kBlockHeaderSize) throw ArchiveError("truncated block header");
    uint8_t type = archive[pos];
    uint32_t block_len = GetU32(archive + pos + 1);
    uint32_t payload_len = GetU32(archive + pos + 5);
    pos += kBlockHeaderSize;
    if (type > 1) throw ArchiveError("unknown block type");
    if (block_len == 0 || block_len > kMaxBlockOriginal)
      throw ArchiveError("invalid block length");
    if (payload_len > kMaxBlockOriginal)
      throw ArchiveError("invalid payload length");
    if (out.size() + block_len > h.length)
      throw ArchiveError("blocks overrun declared length");
    if (payload_len > len - pos) throw ArchiveError("truncated block payload");
    size_t before = buf.size();
    DecodeBlock(model, h.model_id, use_match, type, archive + pos,
                payload_len, buf, block_len);
    pos += payload_len;
    out.insert(out.end(), buf.begin() + before, buf.end());
    TrimHistory(buf);
    ++blocks;
    if (type == 0) ++stored_blocks;
  }
  if (pos != len) throw ArchiveError("trailing bytes after final block");
  if (out.size() != h.length) throw ArchiveError("decoded length mismatch");
  if (Sha256Of(out.data(), out.size()) != h.digest)
    throw ArchiveError("SHA-256 mismatch");
  if (stats) *stats = StatsOf(model, blocks, stored_blocks);
  return out;
}

// ------------------------------------------------------- streaming file I/O
struct StreamResult {
  Header header;
  CodecStats stats;
  uint64_t archive_bytes = 0;
};

bool ReadExact(std::ifstream& in, uint8_t* dst, size_t len) {
  if (len == 0) return true;
  in.read(reinterpret_cast<char*>(dst), std::streamsize(len));
  return size_t(in.gcount()) == len;
}

void WriteAll(std::ofstream& out, const uint8_t* src, size_t len,
              const std::string& what) {
  if (len == 0) return;
  out.write(reinterpret_cast<const char*>(src), std::streamsize(len));
  if (!out) throw ArchiveError("write failed: " + what);
}

// Stream-decode an archive. Decoded bytes go to sink (if non-null) and are
// always hashed; the digest is verified against the header before return.
// Resident state: bounded model + history window + one block + payload.
StreamResult DecodeStream(std::ifstream& in, std::ofstream* sink,
                          uint64_t max_original) {
  StreamResult result;
  std::array<uint8_t, kHeaderSize> raw_header;
  if (!ReadExact(in, raw_header.data(), kHeaderSize))
    throw ArchiveError("archive shorter than header");
  result.header = ParseHeader(raw_header.data(), kHeaderSize);
  result.archive_bytes = kHeaderSize;
  const Header& h = result.header;
  if (h.length > max_original)
    throw ArchiveError("declared original length exceeds cap");
  bool use_match = h.flags & kFlagMatch;
  Model model(h.model_id, /*bounded=*/h.version == kVersion);
  Sha256 hasher;
  std::vector<uint8_t> buf;
  std::vector<uint8_t> payload;
  uint64_t covered = 0;
  int blocks = 0, stored_blocks = 0;
  while (covered < h.length) {
    std::array<uint8_t, kBlockHeaderSize> bh;
    if (!ReadExact(in, bh.data(), kBlockHeaderSize))
      throw ArchiveError("truncated block header");
    uint8_t type = bh[0];
    uint32_t block_len = GetU32(bh.data() + 1);
    uint32_t payload_len = GetU32(bh.data() + 5);
    if (type > 1) throw ArchiveError("unknown block type");
    if (block_len == 0 || block_len > kMaxBlockOriginal)
      throw ArchiveError("invalid block length");
    if (payload_len > kMaxBlockOriginal)
      throw ArchiveError("invalid payload length");
    if (covered + block_len > h.length)
      throw ArchiveError("blocks overrun declared length");
    payload.resize(payload_len);
    if (!ReadExact(in, payload.data(), payload_len))
      throw ArchiveError("truncated block payload");
    result.archive_bytes += kBlockHeaderSize + payload_len;
    size_t before = buf.size();
    DecodeBlock(model, h.model_id, use_match, type, payload.data(),
                payload_len, buf, block_len);
    hasher.Update(buf.data() + before, block_len);
    if (sink) WriteAll(*sink, buf.data() + before, block_len, "output");
    TrimHistory(buf);
    covered += block_len;
    ++blocks;
    if (type == 0) ++stored_blocks;
  }
  if (in.peek() != std::char_traits<char>::eof())
    throw ArchiveError("trailing bytes after final block");
  if (hasher.Finish() != h.digest)
    throw ArchiveError("SHA-256 mismatch");
  result.stats = StatsOf(model, blocks, stored_blocks);
  return result;
}

std::array<uint8_t, 32> HashFile(const std::string& path, uint64_t* length) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw ArchiveError("cannot open " + path);
  Sha256 hasher;
  std::vector<uint8_t> chunk(1 << 16);
  uint64_t total = 0;
  while (in) {
    in.read(reinterpret_cast<char*>(chunk.data()),
            std::streamsize(chunk.size()));
    std::streamsize got = in.gcount();
    if (got > 0) {
      hasher.Update(chunk.data(), size_t(got));
      total += uint64_t(got);
    }
  }
  if (in.bad()) throw ArchiveError("cannot read " + path);
  *length = total;
  return hasher.Finish();
}

struct CompressResult {
  uint64_t original_bytes = 0;
  uint64_t archive_bytes = 0;
  std::array<uint8_t, 32> digest{};
  CodecStats stats;
};

// Streaming compress: hash pass, encode pass (block by block, history
// window only), then a streaming decode-verify pass over the temporary
// archive; rename into place only after exact reconstruction verifies.
CompressResult CompressFile(const std::string& input,
                            const std::string& output, int model_id,
                            bool use_match, uint32_t block_size) {
  CompressResult result;
  result.digest = HashFile(input, &result.original_bytes);
  std::string tmp = output + ".apex90-tmp";
  try {
    {
      std::ifstream in(input, std::ios::binary);
      if (!in) throw ArchiveError("cannot open " + input);
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) throw ArchiveError("cannot create " + tmp);
      std::vector<uint8_t> header;
      header.insert(header.end(), kMagic, kMagic + 4);
      header.push_back(kVersion);
      header.push_back(uint8_t(model_id));
      header.push_back(use_match ? kFlagMatch : 0);
      PutU64(header, result.original_bytes);
      header.insert(header.end(), result.digest.begin(), result.digest.end());
      WriteAll(out, header.data(), header.size(), tmp);
      result.archive_bytes = header.size();

      Model model(model_id, /*bounded=*/true);
      std::vector<uint8_t> buf;    // history window + current block
      std::vector<uint8_t> block(block_size);
      uint64_t read_total = 0;
      int blocks = 0, stored_blocks = 0;
      while (true) {
        in.read(reinterpret_cast<char*>(block.data()),
                std::streamsize(block_size));
        std::streamsize got = in.gcount();
        if (got == 0) break;
        read_total += uint64_t(got);
        size_t block_start = buf.size();
        buf.insert(buf.end(), block.begin(), block.begin() + got);
        std::vector<uint8_t> payload;
        bool stored = EncodeBlock(model, model_id, use_match, buf.data(),
                                  block_start, buf.size(), &payload);
        std::vector<uint8_t> bh;
        bh.push_back(stored ? 0 : 1);
        PutU32(bh, uint32_t(got));
        PutU32(bh, uint32_t(stored ? got
                                   : std::streamsize(payload.size())));
        WriteAll(out, bh.data(), bh.size(), tmp);
        if (stored) WriteAll(out, buf.data() + block_start, size_t(got), tmp);
        else WriteAll(out, payload.data(), payload.size(), tmp);
        result.archive_bytes += bh.size() +
            (stored ? uint64_t(got) : uint64_t(payload.size()));
        ++blocks;
        if (stored) ++stored_blocks;
        TrimHistory(buf);
        if (got < std::streamsize(block_size)) break;
      }
      if (in.bad()) throw ArchiveError("cannot read " + input);
      if (read_total != result.original_bytes)
        throw ArchiveError("input changed during compression");
      result.stats = StatsOf(model, blocks, stored_blocks);
      out.flush();
      if (!out) throw ArchiveError("write failed: " + tmp);
    }
    // Exact-reconstruction self-check, streamed (hash only).
    std::ifstream check(tmp, std::ios::binary);
    if (!check) throw ArchiveError("cannot reopen " + tmp);
    StreamResult verified = DecodeStream(check, nullptr, kDefaultMaxOriginal);
    if (verified.header.length != result.original_bytes ||
        verified.header.digest != result.digest)
      throw ArchiveError("internal round-trip check failed");
    if (std::rename(tmp.c_str(), output.c_str()) != 0)
      throw ArchiveError("cannot rename to " + output);
  } catch (...) {
    std::remove(tmp.c_str());
    throw;
  }
  return result;
}

// Streaming decompress to a temporary file; rename only after the SHA-256
// in the header verifies, so corrupt archives never produce output.
StreamResult DecompressFile(const std::string& archive,
                            const std::string& output,
                            uint64_t max_original) {
  std::ifstream in(archive, std::ios::binary);
  if (!in) throw ArchiveError("cannot open " + archive);
  std::string tmp = output + ".apex90-tmp";
  try {
    StreamResult result;
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) throw ArchiveError("cannot create " + tmp);
      result = DecodeStream(in, &out, max_original);
      out.flush();
      if (!out) throw ArchiveError("write failed: " + tmp);
    }
    if (std::rename(tmp.c_str(), output.c_str()) != 0)
      throw ArchiveError("cannot rename to " + output);
    return result;
  } catch (...) {
    std::remove(tmp.c_str());
    throw;
  }
}

// --------------------------------------------------------------------- CLI
void Usage() {
  std::cerr <<
    "apex90-native — Apex90 native statistical compressor v2\n"
    "  compress <input> <output.apx> [--model order0|order1|order2|order3|"
    "mixed2|mixed3|mixed] [--match|--no-match] [--block-size N]\n"
    "  decompress <input.apx> <output> [--max-original N]\n"
    "  verify <archive.apx> [original]\n"
    "  info <archive.apx>\n"
    "  selftest\n";
}

int SelfTest() {
  // SHA-256 known-answer vectors (FIPS 180-4 examples).
  auto empty = Sha256Of(nullptr, 0);
  if (Hex(empty.data(), 32) !=
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") {
    std::cerr << "selftest: SHA-256 empty vector FAILED\n"; return 1;
  }
  const char* abc = "abc";
  auto d = Sha256Of(reinterpret_cast<const uint8_t*>(abc), 3);
  if (Hex(d.data(), 32) !=
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
    std::cerr << "selftest: SHA-256 abc vector FAILED\n"; return 1;
  }
  std::vector<uint8_t> data;
  for (int i = 0; i < 5000; ++i) {
    const char* s = "Apex90 exact reconstruction, every byte counts. ";
    data.insert(data.end(), s, s + std::strlen(s));
  }
  for (int model = 0; model <= 6; ++model) {
    for (bool match : {false, true}) {
      auto archive = Compress(data.data(), data.size(), model, match, 65536);
      auto restored = Decompress(archive.data(), archive.size(),
                                 kDefaultMaxOriginal);
      if (restored != data) {
        std::cerr << "selftest: round trip FAILED model=" << ModelName(model)
                  << " match=" << match << "\n";
        return 1;
      }
    }
  }
  // Bounded-table pruning: 256 KiB of deterministic pseudo-random bytes
  // proliferates order-3/word contexts far past the caps; pruning must
  // trigger, stay synchronized, and reconstruct exactly.
  {
    std::vector<uint8_t> rnd(262144);
    uint64_t state = 0x123456789abcdef0ull;
    for (auto& b : rnd) {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      b = uint8_t(state >> 56);
    }
    CodecStats enc_stats, dec_stats;
    auto archive = Compress(rnd.data(), rnd.size(), kMixed, true,
                            kDefaultBlockSize, &enc_stats);
    auto restored = Decompress(archive.data(), archive.size(),
                               kDefaultMaxOriginal, &dec_stats);
    if (restored != rnd || enc_stats.prune_events == 0 ||
        enc_stats.prune_events != dec_stats.prune_events ||
        enc_stats.contexts_evicted != dec_stats.contexts_evicted ||
        enc_stats.order3_contexts > kOrder3Cap ||
        enc_stats.word_contexts > kWordCap) {
      std::cerr << "selftest: bounded pruning FAILED (prunes="
                << enc_stats.prune_events << "/" << dec_stats.prune_events
                << ")\n";
      return 1;
    }
  }
  // Legacy v2 decode path: a mixed archive's coded stream does not depend
  // on entry order, so relabeling it v2 exercises the legacy unbounded
  // model exactly as a real v2 mixed archive would decode.
  {
    auto archive = Compress(data.data(), data.size(), kMixed, true, 65536);
    archive[4] = kLegacyVersion;
    auto restored = Decompress(archive.data(), archive.size(),
                               kDefaultMaxOriginal);
    if (restored != data) {
      std::cerr << "selftest: legacy v2 decode FAILED\n";
      return 1;
    }
  }
  std::cout << "selftest: OK (SHA-256 vectors, 7 models x match on/off, "
               "bounded pruning, legacy v2 decode)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { Usage(); return 2; }
  std::string cmd = argv[1];
  try {
    if (cmd == "selftest") return SelfTest();
    if (cmd == "compress") {
      if (argc < 4) { Usage(); return 2; }
      std::string input = argv[2], output = argv[3];
      int model_id = kMixed;
      bool use_match = true;
      uint32_t block_size = kDefaultBlockSize;
      for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
          if (!ModelFromName(argv[++i], &model_id))
            throw ArchiveError("unknown model " + std::string(argv[i]));
        } else if (arg == "--match") use_match = true;
        else if (arg == "--no-match") use_match = false;
        else if (arg == "--block-size" && i + 1 < argc) {
          long v = std::strtol(argv[++i], nullptr, 10);
          if (v < 1024 || v > int64_t(kMaxBlockOriginal))
            throw ArchiveError("block size out of range");
          block_size = uint32_t(v);
        } else throw ArchiveError("unknown option " + arg);
      }
      CompressResult r = CompressFile(input, output, model_id, use_match,
                                      block_size);
      std::cout << r.original_bytes << " -> " << r.archive_bytes
                << " bytes (model=" << ModelName(model_id)
                << ", match=" << (use_match ? "true" : "false")
                << ", blocks=" << r.stats.blocks
                << ", stored_blocks=" << r.stats.stored_blocks
                << ", order2_contexts=" << r.stats.order2_contexts
                << ", order3_contexts=" << r.stats.order3_contexts
                << ", word_contexts=" << r.stats.word_contexts
                << ", prune_events=" << r.stats.prune_events
                << ", contexts_evicted=" << r.stats.contexts_evicted
                << ", sha256=" << Hex(r.digest.data(), 32) << ")\n";
      return 0;
    }
    if (cmd == "decompress") {
      if (argc < 4) { Usage(); return 2; }
      uint64_t max_original = kDefaultMaxOriginal;
      for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--max-original" && i + 1 < argc)
          max_original = std::strtoull(argv[++i], nullptr, 10);
        else throw ArchiveError("unknown option " + arg);
      }
      StreamResult r = DecompressFile(argv[2], argv[3], max_original);
      std::cout << "restored " << r.header.length
                << " bytes, SHA-256 verified\n";
      return 0;
    }
    if (cmd == "verify" || cmd == "info") {
      if (argc < 3) { Usage(); return 2; }
      std::ifstream in(argv[2], std::ios::binary);
      if (!in) throw ArchiveError(std::string("cannot open ") + argv[2]);
      if (cmd == "info") {
        std::array<uint8_t, kHeaderSize> raw;
        if (!ReadExact(in, raw.data(), kHeaderSize))
          throw ArchiveError("archive shorter than header");
        Header h = ParseHeader(raw.data(), kHeaderSize);
        uint64_t archive_bytes = kHeaderSize;
        uint64_t covered = 0;
        int blocks = 0, stored = 0;
        while (covered < h.length) {
          std::array<uint8_t, kBlockHeaderSize> bh;
          if (!ReadExact(in, bh.data(), kBlockHeaderSize))
            throw ArchiveError("truncated block header");
          uint8_t type = bh[0];
          uint32_t block_len = GetU32(bh.data() + 1);
          uint32_t payload_len = GetU32(bh.data() + 5);
          if (type > 1 || block_len == 0 || block_len > kMaxBlockOriginal ||
              payload_len > kMaxBlockOriginal)
            throw ArchiveError("invalid block header");
          in.seekg(payload_len, std::ios::cur);
          if (!in) throw ArchiveError("truncated block payload");
          archive_bytes += kBlockHeaderSize + payload_len;
          covered += block_len;
          ++blocks;
          if (type == 0) ++stored;
        }
        if (covered != h.length) throw ArchiveError("blocks overrun length");
        if (in.peek() != std::char_traits<char>::eof())
          throw ArchiveError("trailing bytes");
        std::cout << "version: " << h.version << "\n"
                  << "model: " << ModelName(h.model_id) << "\n"
                  << "match: " << ((h.flags & kFlagMatch) ? "true" : "false") << "\n"
                  << "original_bytes: " << h.length << "\n"
                  << "archive_bytes: " << archive_bytes << "\n"
                  << "header_bytes: " << kHeaderSize << "\n"
                  << "sha256: " << Hex(h.digest.data(), 32) << "\n"
                  << "blocks: " << blocks << "\n"
                  << "stored_blocks: " << stored << "\n";
        return 0;
      }
      StreamResult r = DecodeStream(in, nullptr, kDefaultMaxOriginal);
      std::cout << "version: " << r.header.version << "\n"
                << "model: " << ModelName(r.header.model_id) << "\n"
                << "match: "
                << ((r.header.flags & kFlagMatch) ? "true" : "false") << "\n"
                << "original_bytes: " << r.header.length << "\n"
                << "archive_bytes: " << r.archive_bytes << "\n"
                << "header_bytes: " << kHeaderSize << "\n"
                << "sha256: " << Hex(r.header.digest.data(), 32) << "\n"
                << "restored_sha256: "
                << Hex(r.header.digest.data(), 32) << "\n"
                << "verified: true\n";
      if (argc >= 4) {
        uint64_t original_len = 0;
        auto original_digest = HashFile(argv[3], &original_len);
        bool same = original_len == r.header.length &&
                    original_digest == r.header.digest;
        std::cout << "matches_original: " << (same ? "true" : "false") << "\n";
        if (!same) throw ArchiveError("restored data differs from supplied original");
      }
      return 0;
    }
    Usage();
    return 2;
  } catch (const std::exception& exc) {
    std::cerr << "error: " << exc.what() << "\n";
    return 1;
  }
}

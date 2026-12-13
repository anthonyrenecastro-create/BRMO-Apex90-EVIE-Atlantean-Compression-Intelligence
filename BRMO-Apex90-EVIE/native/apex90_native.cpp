// Apex90 native statistical compressor v1 (BRMO Apex90 / EVIE Atlantean).
//
// Single-file C++17, standard library only, deterministic, exact lossless.
// Original implementation for Axiom Zeta Innovations R&D; no third-party
// compressor code. See README.md and BENCHMARKS_NATIVE.md in this directory.
//
// Format v2:
//   47-byte header: magic "APX9", version(2), model id, flags,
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
constexpr uint8_t kVersion = 2;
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
constexpr int kMatchCandidates = 32;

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
  std::unordered_map<uint32_t, BitModel> models_;
};
// Context ids: 0 = match flag, 1000.. = match length gamma, 2000.. = distance.

// ------------------------------------------------------------ context model
struct Context {
  // Sparse counts in insertion order; encoder cum-frequencies and decoder
  // scans both follow this order, so the two sides stay synchronized.
  std::vector<std::pair<uint8_t, uint16_t>> entries;
  uint32_t total = 0;
  uint32_t CountOf(int sym) const {
    for (auto& e : entries) if (e.first == sym) return e.second;
    return 0;
  }
  void Add(int sym) {
    for (auto& e : entries) {
      if (e.first == sym) { ++e.second; ++total; RescaleIfNeeded(); return; }
    }
    entries.emplace_back(uint8_t(sym), 1);
    ++total;
    RescaleIfNeeded();
  }
  void RescaleIfNeeded() {
    if (total < kRescaleAt) return;
    total = 0;
    for (auto& e : entries) { e.second = uint16_t((e.second + 1) >> 1); total += e.second; }
  }
};

bool IsAlpha(uint8_t b) {
  return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b >= 0x80;
}

class Model {
 public:
  explicit Model(int model_id) : id_(model_id), max_order_(MaxOrder(model_id)) {
    order1_.fill(nullptr);
    partial_.fill(nullptr);
    if (max_order_ >= 2) order2_.assign(65536, nullptr);
    if (max_order_ >= 3) order3_.reserve(1 << 16);
    if (id_ == kMixed) word_.reserve(1 << 14);
  }
  ~Model() {
    for (auto* c : order1_) delete c;
    for (auto* c : partial_) delete c;
    for (auto* c : order2_) delete c;
    for (auto& kv : order3_) delete kv.second;
    for (auto& kv : word_) delete kv.second;
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Contexts predicting the byte at hist[pos], lowest level first.
  // Levels: order0, order1, [partial, word], order2, order3 as configured.
  int Levels(const uint8_t* hist, size_t pos,
             std::array<const Context*, 8>& out) const {
    int n = 0;
    out[n++] = &order0_;
    if (max_order_ >= 1) out[n++] = order1_[Prev(hist, pos, 1)];
    if (id_ == kMixed) {
      out[n++] = partial_[(Prev(hist, pos, 1) << 4) | (Prev(hist, pos, 2) >> 4)];
      const Context* w = WordContext(hist, pos, false);
      if (w) out[n++] = w;
    }
    if (max_order_ >= 2)
      out[n++] = order2_[(Prev(hist, pos, 2) << 8) | Prev(hist, pos, 1)];
    if (max_order_ >= 3) {
      uint32_t key = (uint32_t(Prev(hist, pos, 3)) << 16) |
                     (uint32_t(Prev(hist, pos, 2)) << 8) | Prev(hist, pos, 1);
      auto it = order3_.find(key);
      out[n++] = it == order3_.end() ? nullptr : it->second;
    }
    return n;
  }

  // Pure PPM context for a specific order (nullptr if unseen).
  const Context* OrderContext(const uint8_t* hist, size_t pos, int order) const {
    switch (order) {
      case 0: return &order0_;
      case 1: return order1_[Prev(hist, pos, 1)];
      case 2: return order2_[(Prev(hist, pos, 2) << 8) | Prev(hist, pos, 1)];
      default: {
        uint32_t key = (uint32_t(Prev(hist, pos, 3)) << 16) |
                       (uint32_t(Prev(hist, pos, 2)) << 8) | Prev(hist, pos, 1);
        auto it = order3_.find(key);
        return it == order3_.end() ? nullptr : it->second;
      }
    }
  }

  void Update(const uint8_t* hist, size_t pos, int sym) {
    order0_.Add(sym);
    if (max_order_ >= 1) GetOrCreate(order1_[Prev(hist, pos, 1)])->Add(sym);
    if (id_ == kMixed) {
      GetOrCreate(partial_[(Prev(hist, pos, 1) << 4) | (Prev(hist, pos, 2) >> 4)])->Add(sym);
      Context* w = const_cast<Context*>(WordContext(hist, pos, true));
      if (w) w->Add(sym);
    }
    if (max_order_ >= 2)
      GetOrCreate(order2_[(Prev(hist, pos, 2) << 8) | Prev(hist, pos, 1)])->Add(sym);
    if (max_order_ >= 3) {
      uint32_t key = (uint32_t(Prev(hist, pos, 3)) << 16) |
                     (uint32_t(Prev(hist, pos, 2)) << 8) | Prev(hist, pos, 1);
      auto& slot = order3_[key];
      if (!slot) slot = new Context();
      slot->Add(sym);
    }
  }

  // Interpolated mixed distribution quantized to frequencies (sum <= 2^15).
  // P_level(x) = (count(x) + esc * P_lower(x)) / (total + esc), esc = distinct,
  // P_below_order0 = uniform. Fixed-point: probabilities scaled by 2^24,
  // represented sparsely as base + per-symbol increments. Deterministic.
  void MixedFrequencies(const uint8_t* hist, size_t pos,
                        std::array<uint32_t, 256>& freqs) const {
    constexpr uint32_t kScale = 1u << 24;
    uint32_t base = kScale / 256;
    // inc[] is scratch; touched_ lists symbols with nonzero increments.
    std::fill(inc_.begin(), inc_.end(), 0u);
    touched_.clear();
    std::array<const Context*, 8> levels;
    int nlevels = Levels(hist, pos, levels);
    bool seen[256] = {};
    for (int li = 0; li < nlevels; ++li) {
      const Context* cc = levels[li];
      if (!cc || cc->total == 0) continue;
      uint32_t esc = uint32_t(cc->entries.size());
      uint32_t denom = cc->total + esc;
      // Reciprocal multiply instead of per-symbol division; deterministic
      // on both sides (same integer arithmetic in encoder and decoder).
      uint64_t inv = (1ull << 32) / denom;
      base = uint32_t((uint64_t(base) * esc * inv) >> 32);
      for (int sym : touched_)
        inc_[sym] = uint32_t((uint64_t(inc_[sym]) * esc * inv) >> 32);
      for (auto& e : cc->entries) {
        if (!seen[e.first]) { seen[e.first] = true; touched_.push_back(e.first); }
        inc_[e.first] += uint32_t((uint64_t(e.second) * kScale * inv) >> 32);
      }
    }
    for (int sym = 0; sym < 256; ++sym) {
      uint32_t p = base + inc_[sym];
      uint32_t f = (p + 512) >> 10;  // p * 2^14 / 2^24, rounded
      freqs[sym] = f ? f : 1;
    }
  }

  // Estimated P(sym) under the mixed interpolation (encoder cost model only;
  // never affects decoder synchronization).
  double SymbolProb(const uint8_t* hist, size_t pos, int sym) const {
    double p = 1.0 / 256.0;
    std::array<const Context*, 8> levels;
    int nlevels = Levels(hist, pos, levels);
    for (int li = 0; li < nlevels; ++li) {
      const Context* cc = levels[li];
      if (!cc || cc->total == 0) continue;
      double esc = double(cc->entries.size());
      p = (cc->CountOf(sym) + esc * p) / (cc->total + esc);
    }
    return p;
  }

 private:
  static uint8_t Prev(const uint8_t* hist, size_t pos, size_t back) {
    return pos >= back ? hist[pos - back] : 0;
  }
  static Context* GetOrCreate(Context*& slot) {
    if (!slot) slot = new Context();
    return slot;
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
    auto it = word_.find(hash);
    if (it != word_.end()) return it->second;
    if (!create) return nullptr;
    Context* c = new Context();
    word_.emplace(hash, c);
    return c;
  }

  int id_;
  int max_order_;
  Context order0_;
  std::array<Context*, 256> order1_{};
  std::array<Context*, 4096> partial_{};
  std::vector<Context*> order2_;
  mutable std::unordered_map<uint32_t, Context*> order3_;
  mutable std::unordered_map<uint64_t, Context*> word_;
  mutable std::array<uint32_t, 256> inc_{};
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
  *total = cc->total + uint32_t(cc->entries.size());
  if (symbol == kEscape) {
    *cum = cc->total; *freq = uint32_t(cc->entries.size()); return true;
  }
  uint32_t acc = 0;
  for (auto& e : cc->entries) {
    if (e.first == symbol) { *cum = acc; *freq = e.second; return true; }
    acc += e.second;
  }
  return false;
}
// Inverse: symbol whose interval contains cum (insertion order, then escape).
int PpmSymbolAt(const Context* cc, uint32_t cum, uint32_t* start, uint32_t* freq) {
  if (!cc || cc->total == 0) { *start = 0; *freq = 1; return kEscape; }
  if (cum >= cc->total) {
    *start = cc->total; *freq = uint32_t(cc->entries.size()); return kEscape;
  }
  uint32_t acc = 0;
  for (auto& e : cc->entries) {
    if (cum < acc + e.second) { *start = acc; *freq = e.second; return e.first; }
    acc += e.second;
  }
  throw ArchiveError("cumulative frequency out of range");  // unreachable
}

void EncodeLiteral(RangeEncoder& enc, Model& model, int model_id,
                   const uint8_t* hist, size_t pos, int symbol) {
  if (IsMixed(model_id)) {
    std::array<uint32_t, 256> freqs;
    model.MixedFrequencies(hist, pos, freqs);
    uint32_t cum = 0, total = 0;
    for (int s = 0; s < 256; ++s) { if (s < symbol) cum += freqs[s]; total += freqs[s]; }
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
    model.MixedFrequencies(hist, pos, freqs);
    uint32_t total = 0;
    for (uint32_t f : freqs) total += f;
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
          ? 1 : cc->total + uint32_t(cc->entries.size());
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
      // Hash collisions are possible: verify the first kMatchMin bytes.
      if (std::memcmp(data_ + cand, data_ + pos, kMatchMin) != 0) continue;
      int length = kMatchMin;
      while (length < max_len && data_[cand + length] == data_[pos + length])
        ++length;
      if (length > best_len) {
        best_len = length; best_dist = int(dist);
        if (best_len >= max_len) break;
      }
      if (++checked >= kMatchCandidates) break;
    }
    return {best_len, best_dist};
  }

 private:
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
  int model_id;
  uint8_t flags;
  uint64_t length;
  std::array<uint8_t, 32> digest;
};

Header ParseHeader(const uint8_t* data, size_t len) {
  if (len < kHeaderSize) throw ArchiveError("archive shorter than header");
  if (std::memcmp(data, kMagic, 4) != 0) throw ArchiveError("bad magic");
  if (data[4] != kVersion)
    throw ArchiveError("unsupported version " + std::to_string(data[4]));
  Header h;
  h.model_id = data[5];
  if (h.model_id > 6) throw ArchiveError("unknown model id " + std::to_string(h.model_id));
  h.flags = data[6];
  if (h.flags & ~kKnownFlags) throw ArchiveError("unknown flags");
  h.length = GetU64(data + 7);
  std::memcpy(h.digest.data(), data + 15, 32);
  return h;
}

std::vector<uint8_t> Compress(const uint8_t* data, size_t n, int model_id,
                              bool use_match, uint32_t block_size) {
  if (n > 0x7FFFFFFFull) throw ArchiveError("input too large for native v1");
  Model model(model_id);
  std::unique_ptr<MatchFinder> finder;
  if (use_match) finder.reset(new MatchFinder(data, n));

  std::vector<uint8_t> archive;
  archive.insert(archive.end(), kMagic, kMagic + 4);
  archive.push_back(kVersion);
  archive.push_back(uint8_t(model_id));
  archive.push_back(use_match ? kFlagMatch : 0);
  PutU64(archive, n);
  auto digest = Sha256Of(data, n);
  archive.insert(archive.end(), digest.begin(), digest.end());

  size_t block_start = 0;
  while (block_start < n) {
    size_t block_end = std::min(n, block_start + block_size);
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
          double p_flag = bits.FlagProbOne();
          double token_bits = -std::log2(std::max(p_flag, 1e-9)) +
              GammaBits(uint32_t(length - (kMatchMin - 1))) +
              GammaBits(uint32_t(distance));
          double literal_bits = 0.0;
          double flag0_bits = -std::log2(std::max(1.0 - p_flag, 1e-9));
          for (int i = 0; i < length; ++i) {
            double p = model.SymbolProb(data, pos + i, data[pos + i]);
            literal_bits += flag0_bits - std::log2(std::max(p, 1e-12));
            if (literal_bits > token_bits + 1.0) break;  // early accept
          }
          if (token_bits + 1.0 >= literal_bits) length = 0;  // reject match
        }
      }
      if (finder && length >= kMatchMin) {
        bits.EncodeBit(enc, 0, 1);
        bits.EncodeGamma(enc, 1000, uint32_t(length - (kMatchMin - 1)));
        bits.EncodeGamma(enc, 2000, uint32_t(distance));
        for (int i = 0; i < length; ++i) {
          finder->Insert(pos + i);
          model.Update(data, pos + i, data[pos + i]);
        }
        pos += length;
      } else {
        if (finder) {
          bits.EncodeBit(enc, 0, 0);
          finder->Insert(pos);
        }
        EncodeLiteral(enc, model, model_id, data, pos, data[pos]);
        ++pos;
      }
    }
    std::vector<uint8_t> payload = enc.Flush();
    size_t block_len = block_end - block_start;
    // Stored-block fallback: never expand incompressible data. Model state
    // after the trial encode equals the state from feeding the raw bytes,
    // which is exactly what the decoder does for a stored block.
    bool stored = payload.size() >= block_len;
    archive.push_back(stored ? 0 : 1);
    PutU32(archive, uint32_t(block_len));
    PutU32(archive, uint32_t(stored ? block_len : payload.size()));
    if (stored) archive.insert(archive.end(), data + block_start, data + block_end);
    else archive.insert(archive.end(), payload.begin(), payload.end());
    block_start = block_end;
  }
  return archive;
}

std::vector<uint8_t> Decompress(const uint8_t* archive, size_t len,
                                uint64_t max_original) {
  Header h = ParseHeader(archive, len);
  if (h.length > max_original)
    throw ArchiveError("declared original length exceeds cap");
  bool use_match = h.flags & kFlagMatch;
  Model model(h.model_id);
  std::vector<uint8_t> out;
  out.reserve(size_t(std::min<uint64_t>(h.length, 1ull << 26)));
  size_t pos = kHeaderSize;
  while (out.size() < h.length) {
    if (len - pos < kBlockHeaderSize) throw ArchiveError("truncated block header");
    uint8_t type = archive[pos];
    uint32_t block_len = GetU32(archive + pos + 1);
    uint32_t payload_len = GetU32(archive + pos + 5);
    pos += kBlockHeaderSize;
    if (type > 1) throw ArchiveError("unknown block type");
    if (block_len == 0 || block_len > kMaxBlockOriginal)
      throw ArchiveError("invalid block length");
    if (out.size() + block_len > h.length)
      throw ArchiveError("blocks overrun declared length");
    if (payload_len > len - pos) throw ArchiveError("truncated block payload");
    const uint8_t* payload = archive + pos;
    pos += payload_len;
    size_t block_target = out.size() + block_len;
    if (type == 0) {
      if (payload_len != block_len)
        throw ArchiveError("stored block length mismatch");
      for (uint32_t i = 0; i < block_len; ++i) {
        model.Update(out.data(), out.size(), payload[i]);
        out.push_back(payload[i]);
      }
    } else {
      BitCoder bits;
      RangeDecoder dec(payload, payload_len);
      while (out.size() < block_target) {
        if (use_match && bits.DecodeBit(dec, 0) == 1) {
          int mlen = int(bits.DecodeGamma(dec, 1000, kMatchMax - (kMatchMin - 1))) +
                     (kMatchMin - 1);
          uint32_t dist = bits.DecodeGamma(dec, 2000, kMatchWindow);
          if (dist == 0 || dist > out.size())
            throw ArchiveError("match distance beyond start of output");
          if (out.size() + mlen > block_target)
            throw ArchiveError("match overruns block length");
          size_t start = out.size() - dist;
          for (int i = 0; i < mlen; ++i) {
            uint8_t byte = out[start + i];
            model.Update(out.data(), out.size(), byte);
            out.push_back(byte);
          }
        } else {
          // hist pointer may move as out grows; pass fresh each time.
          int sym = DecodeLiteral(dec, model, h.model_id, out.data(), out.size());
          out.push_back(uint8_t(sym));
        }
      }
    }
  }
  if (pos != len) throw ArchiveError("trailing bytes after final block");
  if (out.size() != h.length) throw ArchiveError("decoded length mismatch");
  if (Sha256Of(out.data(), out.size()) != h.digest)
    throw ArchiveError("SHA-256 mismatch");
  return out;
}

// --------------------------------------------------------------------- CLI
std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream fh(path, std::ios::binary);
  if (!fh) throw ArchiveError("cannot open " + path);
  fh.seekg(0, std::ios::end);
  std::streamoff size = fh.tellg();
  if (size < 0) throw ArchiveError("cannot stat " + path);
  fh.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (size > 0 && !fh.read(reinterpret_cast<char*>(data.data()), size))
    throw ArchiveError("cannot read " + path);
  return data;
}

void WriteAtomic(const std::string& path, const std::vector<uint8_t>& data) {
  std::string tmp = path + ".apex90-tmp";
  {
    std::ofstream fh(tmp, std::ios::binary | std::ios::trunc);
    if (!fh) throw ArchiveError("cannot create " + tmp);
    if (!data.empty())
      fh.write(reinterpret_cast<const char*>(data.data()), data.size());
    fh.flush();
    if (!fh) { std::remove(tmp.c_str()); throw ArchiveError("write failed " + tmp); }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw ArchiveError("cannot rename to " + path);
  }
}

void Usage() {
  std::cerr <<
    "apex90-native — Apex90 native statistical compressor v1\n"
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
  std::cout << "selftest: OK (SHA-256 vectors, 7 models x match on/off)\n";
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
      auto data = ReadFile(input);
      auto archive = Compress(data.data(), data.size(), model_id, use_match,
                              block_size);
      // Self-check exact reconstruction before writing anything.
      auto restored = Decompress(archive.data(), archive.size(),
                                 kDefaultMaxOriginal);
      if (restored != data) throw ArchiveError("internal round-trip check failed");
      WriteAtomic(output, archive);
      auto digest = Sha256Of(data.data(), data.size());
      std::cout << data.size() << " -> " << archive.size() << " bytes (model="
                << ModelName(model_id) << ", match=" << (use_match ? "true" : "false")
                << ", sha256=" << Hex(digest.data(), 32) << ")\n";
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
      auto archive = ReadFile(argv[2]);
      auto data = Decompress(archive.data(), archive.size(), max_original);
      WriteAtomic(argv[3], data);  // only after SHA-256 verification
      std::cout << "restored " << data.size() << " bytes, SHA-256 verified\n";
      return 0;
    }
    if (cmd == "verify" || cmd == "info") {
      if (argc < 3) { Usage(); return 2; }
      auto archive = ReadFile(argv[2]);
      Header h = ParseHeader(archive.data(), archive.size());
      std::cout << "model: " << ModelName(h.model_id) << "\n"
                << "match: " << ((h.flags & kFlagMatch) ? "true" : "false") << "\n"
                << "original_bytes: " << h.length << "\n"
                << "archive_bytes: " << archive.size() << "\n"
                << "header_bytes: " << kHeaderSize << "\n"
                << "sha256: " << Hex(h.digest.data(), 32) << "\n";
      if (cmd == "info") {
        size_t pos = kHeaderSize;
        uint64_t covered = 0;
        int blocks = 0, stored = 0;
        while (covered < h.length) {
          if (archive.size() - pos < kBlockHeaderSize)
            throw ArchiveError("truncated block header");
          uint8_t type = archive[pos];
          uint32_t block_len = GetU32(archive.data() + pos + 1);
          uint32_t payload_len = GetU32(archive.data() + pos + 5);
          if (type > 1 || block_len == 0 || block_len > kMaxBlockOriginal)
            throw ArchiveError("invalid block header");
          pos += kBlockHeaderSize;
          if (payload_len > archive.size() - pos)
            throw ArchiveError("truncated block payload");
          pos += payload_len;
          covered += block_len;
          ++blocks;
          if (type == 0) ++stored;
        }
        if (pos != archive.size()) throw ArchiveError("trailing bytes");
        std::cout << "blocks: " << blocks << "\n"
                  << "stored_blocks: " << stored << "\n";
        return 0;
      }
      auto restored = Decompress(archive.data(), archive.size(),
                                 kDefaultMaxOriginal);
      auto digest = Sha256Of(restored.data(), restored.size());
      std::cout << "restored_sha256: " << Hex(digest.data(), 32) << "\n"
                << "verified: true\n";
      if (argc >= 4) {
        auto original = ReadFile(argv[3]);
        bool same = original == restored;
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

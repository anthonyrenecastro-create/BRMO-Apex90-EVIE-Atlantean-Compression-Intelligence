// Apex90 cmix-class context-mixing codec v0.1
// PAQ/cmix architecture: bit-wise arithmetic coding, many hashed context
// models, logistic (neural) mixing with context-selected weights updated
// online, SSE-style secondary calibration, match model as bit predictor,
// and an external-predictor (EVIE-CE) probability-dump input hook.
// Range coder adapted from Anthony's apex90_native.cpp (same scheme).
// Deterministic integer/fixed-point throughout: encoder and decoder perform
// identical integer operations and therefore agree exactly.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  size_t n = size_t(f.tellg());
  f.seekg(0);
  std::vector<uint8_t> d(n);
  if (n && !f.read(reinterpret_cast<char*>(d.data()), n))
    throw std::runtime_error("read failed " + path);
  return d;
}
static void WriteFile(const std::string& path, const std::vector<uint8_t>& d) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  if (!d.empty()) f.write(reinterpret_cast<const char*>(d.data()), d.size());
  if (!f) throw std::runtime_error("write failed " + path);
}

// ------------------------------------------------------------ range coder
// 32-bit byte range coder with carry-safe cache shifting (from
// apex90_native.cpp). Probabilities are P(bit=1) scaled by 4096.
class RangeEncoder {
 public:
  void EncodeBit(int bit, uint32_t p1) {
    const uint32_t den = 4096;
    uint32_t cum = bit ? den - p1 : 0;
    uint32_t freq = bit ? p1 : den - p1;
    range_ /= den;
    low_ += uint64_t(cum) * range_;
    range_ *= freq;
    while (range_ < (1u << 24)) { range_ <<= 8; ShiftLow(); }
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
    } else ++cache_size_;
    low_ = (low_ << 8) & 0xFFFFFFFFull;
  }
  uint64_t low_ = 0;
  uint32_t range_ = 0xFFFFFFFFu;
  uint32_t cache_ = 0, cache_size_ = 1;
  std::vector<uint8_t> out_;
};
class RangeDecoder {
 public:
  RangeDecoder(const uint8_t* data, size_t len) : data_(data), len_(len) {
    if (len < 5) throw std::runtime_error("payload too short");
    code_ = 0;
    for (int i = 0; i < 5; ++i) code_ = (code_ << 8) | data_[i];
    pos_ = 5;
  }
  int DecodeBit(uint32_t p1) {
    const uint32_t den = 4096;
    range_ /= den;
    uint64_t cum = code_ / range_;
    int bit = cum >= den - p1 ? 1 : 0;
    uint32_t c = bit ? den - p1 : 0;
    uint32_t freq = bit ? p1 : den - p1;
    code_ -= uint64_t(c) * range_;
    range_ *= freq;
    while (range_ < (1u << 24)) {
      uint8_t byte = pos_ < len_ ? data_[pos_] : 0;
      ++pos_;
      code_ = ((code_ << 8) | byte) & 0xFFFFFFFFull;
      range_ <<= 8;
    }
    return bit;
  }
 private:
  const uint8_t* data_; size_t len_; size_t pos_ = 0;
  uint64_t code_ = 0; uint32_t range_ = 0xFFFFFFFFu;
};

// ------------------------------------------------------- stretch / squash
// stretch(p): logit(p/4096)*256, clamped. squash(x): sigmoid(x/256)*4096.
static std::array<int, 4097> MakeStretch() {
  std::array<int, 4097> t{};
  for (int p = 0; p <= 4096; ++p) {
    double q = std::min(4095.0, std::max(1.0, double(p))) / 4096.0;
    double v = 256.0 * std::log(q / (1.0 - q));
    t[p] = int(std::lround(std::max(-2048.0, std::min(2048.0, v))));
  }
  return t;
}
static std::array<int, 8193> MakeSquash() {  // x in [-4096,4096]
  std::array<int, 8193> t{};
  for (int i = 0; i < 8193; ++i) {
    double x = (i - 4096) / 256.0;
    double q = 1.0 / (1.0 + std::exp(-x));
    t[i] = int(std::lround(q * 4096.0));
  }
  return t;
}

// ------------------------------------------------------------ config
struct Config {
  bool use_match = true;
  bool use_sse = false;  // ablation: SSE hurt on 5MB windows; --sse enables
  int sse_w = 1;          // final = (sse_w*p_sse + p_mix)/(sse_w+1)
  bool small_models = false;
  int mixer_ctx = 3;      // 0=prev byte(256) 1=class+bitpos(128) 2=single
  int lr_shift = 18;
  int w_init = 16;
  int rate_bias = 0;  // added to model update shift (slower adaptation)      // mixer learning-rate shift (tuning; stored)
  bool use_evie = false;
  bool use_dict = false;   // v0.2 dictionary preprocessing layer
  bool use_xml = false;    // v0.2 XML/text preprocessing layer
  bool use_dyn_dict = false; // adaptive word dictionary, no dict file
  bool dict_first = false;   // pipeline order: dict before XML
  bool xml_numbers = false; // BCD digit packing: measured net-negative, opt-in
  int dict_code_width = 2; // set from dictionary size, not stored
  uint8_t Pack() const {
    return uint8_t((use_match ? 1 : 0) | (use_sse ? 2 : 0) |
                   (small_models ? 4 : 0) | (use_evie ? 8 : 0) |
                   ((sse_w & 3) << 4) | ((mixer_ctx & 3) << 6));
  }
  static Config Unpack(uint8_t b, int lr_shift) {
    Config c;
    c.use_match = b & 1; c.use_sse = b & 2; c.small_models = b & 4;
    c.use_evie = b & 8; c.sse_w = (b >> 4) & 3; c.mixer_ctx = (b >> 6) & 3;
    c.lr_shift = lr_shift;
    return c;
  }
};

static inline int XmlSingleIndex(uint8_t b);  // defined with XML layer below
// ------------------------------------------------------------ models
struct Entry {
  uint16_t p = 2048;  // P(bit=1)*4096
  uint8_t n = 0;      // observation count (capped), drives learning rate
  uint8_t pad = 0;
};
struct ModelTable {
  std::vector<Entry> t;
  uint32_t mask = 0;
  int rate_cap = 6;   // max update shift (smaller = faster adaptation)
  ModelTable() = default;
  ModelTable(size_t size, int cap) : t(size), mask(uint32_t(size - 1)), rate_cap(cap) {}
};
static int g_rate_bias = 0;
static inline void EntryUpdate(Entry& e, int bit, int rate_cap) {
  int shift = 1;
  uint8_t n = e.n;
  if (n >= 32) shift = 7; else if (n >= 16) shift = 6;
  else if (n >= 8) shift = 5; else if (n >= 4) shift = 4;
  else if (n >= 2) shift = 3; else if (n >= 1) shift = 2;
  shift += g_rate_bias;
  if (shift < 0) shift = 0;
  if (shift > rate_cap + g_rate_bias) shift = rate_cap + g_rate_bias;
  int target = bit ? 4096 : 0;
  int delta = target - int(e.p);
  e.p = uint16_t(int(e.p) + ((delta + (delta >= 0 ? (1 << (shift - 1)) : -(1 << (shift - 1)))) >> shift));
  if (e.n < 255) ++e.n;
}

static inline uint32_t HashBytes(const uint8_t* c, const int* idx, int k) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < k; ++i) h = (h ^ c[idx[i]]) * 16777619u;
  return h;
}

class Predictor {
 public:
  explicit Predictor(const Config& cfg) : cfg_(cfg) { g_rate_bias = cfg.rate_bias;
    stretch_ = MakeStretch();
    squash_ = MakeSquash();
    // Model tables: index in models_ must match BuildContexts order.
    auto add = [&](size_t sz, int cap) { models_.emplace_back(sz, cap); };
    add(256, 7);          // 0 order0 (partial prefix only)
    add(1 << 16, 7);      // 1 order1 exact
    add(1 << 22, 6);      // 2 order2
    add(1 << 22, 6);      // 3 order3
    if (!cfg_.small_models) {
      add(1 << 22, 5);    // 4 order4
      add(1 << 22, 5);    // 5 order5
      add(1 << 21, 5);    // 6 order6
      add(1 << 21, 5);    // 7 order7
      add(1 << 21, 5);    // 8 order8
      add(1 << 20, 5);    // 9 sparse 1,3,5
      add(1 << 20, 5);    // 10 sparse 2,4,6
      add(1 << 20, 5);    // 11 sparse 1,4,7
      add(1 << 21, 5);    // 12 word
      add(1 << 20, 5);    // 13 prevword+word
      add(1 << 20, 5);    // 14 tag/structure
      add(1 << 20, 4);    // 15 fast order3 (faster rate)
      add(1 << 20, 4);    // 16 fast order5
      add(1 << 12, 6);    // 17 line column bucket + prev class
      add(1 << 20, 5);    // 18 order9
      add(1 << 20, 5);    // 19 order10
      add(1 << 19, 5);    // 20 order12
      add(1 << 20, 5);    // 21 sparse 1,2,4,8
      add(1 << 20, 5);    // 22 word + prev-byte class
    }
    if ((cfg_.use_dict || cfg_.use_xml || cfg_.use_dyn_dict) && !cfg_.small_models) {
      add(1 << 20, 5);    // 23 last token code
      add(1 << 20, 5);    // 24 token code pair
      add(1 << 20, 5);    // 25 last token code + prev-byte class
    }
    n_models_ = int(models_.size());
    n_inputs_ = n_models_ + (cfg_.use_match ? 1 : 0) + (cfg_.use_evie ? 1 : 0);
    int n_ctx = cfg_.mixer_ctx == 0 ? 256 : cfg_.mixer_ctx == 1 ? 128 : cfg_.mixer_ctx == 3 ? 2048 : 1;
    weights_.assign(size_t(n_ctx) * n_inputs_, cfg_.w_init);
    // Match and EVIE inputs start stronger.
    for (int c = 0; c < n_ctx; ++c) {
      if (cfg_.use_match) weights_[size_t(c) * n_inputs_ + n_models_] = 48;
      if (cfg_.use_evie) weights_[size_t(c) * n_inputs_ + n_inputs_ - 1] = 160;
    }
    sse_.assign(256 * 8 * 32, Entry{});
    for (size_t i = 0; i < sse_.size(); ++i)
      sse_[i].p = uint16_t((i & 31) * 128 + 64);  // init to bin centre
    match_table_.assign(1 << 20, -1);
  }

  void SetEvieProbs(const std::vector<uint16_t>* probs) { evie_ = probs; }
  int n_inputs() const { return n_inputs_; }

  // Called once per byte before its 8 bits. hist = bytes decoded so far
  // (encoder: input prefix), pos = index of byte about to be coded.
  void BeginByte(const uint8_t* hist, size_t pos) {
    pos_ = pos;
    uint8_t c[13];
    for (int i = 1; i <= 12; ++i) c[i] = pos >= size_t(i) ? hist[pos - i] : 0;
    prev_ = c[1];
    // Rolling order hashes H[k] = hash(c1..ck)
    uint32_t h = 2166136261u;
    for (int k = 1; k <= 12; ++k) { h = (h ^ c[k]) * 16777619u; order_hash_[k] = h; }
    static const int s135[] = {1, 3, 5}, s246[] = {2, 4, 6}, s147[] = {1, 4, 7}, s1248[] = {1, 2, 4, 8};
    sparse_hash_[0] = HashBytes(c, s135, 3);
    sparse_hash_[1] = HashBytes(c, s246, 3);
    sparse_hash_[2] = HashBytes(c, s147, 3);
    sparse_hash_[3] = HashBytes(c, s1248, 4);
    // Word / tag state is maintained incrementally in EndByte; snapshot here.
    word_ctx_ = word_hash_;
    prevword_ctx_ = prev_word_hash_ * 2654435761u ^ word_hash_;
    tag_ctx_ = in_tag_ ? tag_hash_ : 0x9e3779b9u;
    col_ctx_ = (uint32_t(std::min(col_, 255)) << 4) | ByteClass(c[1]);
    // Match search / continuation.
    match_pred_ = -1;
    if (cfg_.use_match) {
      if (match_len_ < 4 && pos >= 4) {
        uint32_t mh = MatchHash(hist + pos - 4);
        int32_t cand = match_table_[mh & ((1 << 20) - 1)];
        if (cand >= 0 && size_t(cand) + 4 < pos &&
            std::memcmp(hist + cand, hist + pos - 4, 4) == 0) {
          match_ptr_ = size_t(cand) + 4;
          match_len_ = 4;
        }
        // Insert current context AFTER lookup so candidate is a previous
        // occurrence, not this position itself.
        match_table_[mh & ((1 << 20) - 1)] = int32_t(pos - 4);
      }
      if (match_len_ >= 4 && match_ptr_ < pos) { match_pred_ = hist[match_ptr_]; ++dbg_match_pred_; }
      else match_len_ = 0;
    }
  }

  // Predict P(bit=1)*4096 for next bit; prefix = 1 followed by bits so far
  // this byte (PAQ convention, prefix in [1,255]).
  uint32_t Predict(int prefix, int bitpos) {
    uint32_t ctxs[32];
    int m = 0;
    ctxs[m++] = uint32_t(prefix);
    ctxs[m++] = (uint32_t(prev_) << 8) | uint32_t(prefix);
    for (int k = 2; k <= (cfg_.small_models ? 3 : 8); ++k)
      ctxs[m++] = order_hash_[k] ^ (uint32_t(prefix) * 0x9e3779b1u);
    if (!cfg_.small_models) {
      for (int s = 0; s < 3; ++s)
        ctxs[m++] = sparse_hash_[s] ^ (uint32_t(prefix) * 0x85ebca6bu);
      ctxs[m++] = word_ctx_ ^ (uint32_t(prefix) * 0xc2b2ae35u);
      ctxs[m++] = prevword_ctx_ ^ (uint32_t(prefix) * 0x27d4eb2fu);
      ctxs[m++] = tag_ctx_ ^ (uint32_t(prefix) * 0x165667b1u);
      ctxs[m++] = order_hash_[3] ^ (uint32_t(prefix) * 0xd3a2646cu);  // fast o3
      ctxs[m++] = order_hash_[5] ^ (uint32_t(prefix) * 0xfd7046c5u);  // fast o5
      ctxs[m++] = (col_ctx_ << 8) | uint32_t(prefix);
      ctxs[m++] = order_hash_[9] ^ (uint32_t(prefix) * 0x9e3779b1u);
      ctxs[m++] = order_hash_[10] ^ (uint32_t(prefix) * 0x85ebca6bu);
      ctxs[m++] = order_hash_[12] ^ (uint32_t(prefix) * 0xc2b2ae35u);
      ctxs[m++] = sparse_hash_[3] ^ (uint32_t(prefix) * 0x27d4eb2fu);
      ctxs[m++] = (word_ctx_ ^ (uint32_t(ByteClass(prev_)) << 24)) ^
                  (uint32_t(prefix) * 0x165667b1u);
      if (cfg_.use_dict || cfg_.use_xml || cfg_.use_dyn_dict) {
        ctxs[m++] = (uint32_t(last_code_) * 2654435761u) ^ (uint32_t(prefix) * 0x9e3779b1u);
        ctxs[m++] = (uint32_t(prev_code_) * 40503u ^ uint32_t(last_code_) * 2654435761u) ^
                    (uint32_t(prefix) * 0x85ebca6bu);
        ctxs[m++] = (uint32_t(last_code_) * 2654435761u ^
                     (uint32_t(ByteClass(prev_)) << 24)) ^
                    (uint32_t(prefix) * 0xc2b2ae35u);
      }
    }
    // Gather inputs (stretched).
    int idx = 0;
    for (int i = 0; i < n_models_; ++i, ++idx) {
      uint32_t h = ctxs[i];
      if (i >= 2) {  // splitmix32 finalizer: FNV low bits are weak
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
      }
      Entry& e = models_[i].t[h & models_[i].mask];
      entries_[idx] = &e;
      xs_[idx] = stretch_[e.p];
    }
    if (cfg_.use_match) {
      int p = 2048;
      if (match_pred_ >= 0) {
        int conf = std::min(1950, 700 + match_len_ * 90);
        int bit_pred = (match_pred_ >> (7 - bitpos)) & 1;
        p = bit_pred ? 2048 + conf : 2048 - conf;
      }
      xs_[idx++] = stretch_[p];
    }
    if (cfg_.use_evie) {
      int p = 2048;
      if (evie_) p = std::min(4095, std::max(1, int((*evie_)[pos_ * 8 + bitpos])));
      xs_[idx++] = stretch_[p];
    }
    // Logistic mix.
    int mctx = cfg_.mixer_ctx == 0 ? prev_
               : cfg_.mixer_ctx == 1 ? ((prev_ >> 4) << 3) | bitpos
               : cfg_.mixer_ctx == 3 ? (prev_ << 3) | bitpos : 0;
    wbase_ = &weights_[size_t(mctx) * n_inputs_];
    int64_t dot = 0;
    for (int i = 0; i < n_inputs_; ++i) dot += int64_t(wbase_[i]) * xs_[i];
    int x = int(dot >> 8);
    x = std::max(-4096, std::min(4096, x));
    int p_mix = squash_[x + 4096];
    p_mix_ = p_mix;
    int p_final = p_mix;
    sse_entry_ = nullptr;
    if (cfg_.use_sse) {
      sse_entry_ = &sse_[((size_t(prev_) * 8 + bitpos) << 5) | std::min(31, p_mix >> 7)];
      p_final = (cfg_.sse_w * int(sse_entry_->p) + p_mix) / (cfg_.sse_w + 1);
    }
    return uint32_t(std::min(4095, std::max(1, p_final)));
  }

  double dbg_loss_[32] = {}; double dbg_mix_ = 0; long dbg_n_ = 0;
  void Update(int bit) {
    static const bool dbg = std::getenv("MIXER_DEBUG") != nullptr;
    if (dbg) {
      for (int i = 0; i < n_inputs_; ++i) {
        double q = 1.0 / (1.0 + std::exp(-xs_[i] / 256.0));
        dbg_loss_[i] += -std::log2(bit ? q : 1 - q);
      }
      double q = p_mix_ / 4096.0;
      dbg_mix_ += -std::log2(bit ? q : 1 - q);
      ++dbg_n_;
    }
    for (int i = 0; i < n_models_; ++i)
      EntryUpdate(*entries_[i], bit, models_[i].rate_cap);
    // Mixer gradient update on p_mix (pre-SSE).
    int err = (bit << 12) - p_mix_;
    for (int i = 0; i < n_inputs_; ++i) {
      int64_t prod = int64_t(err) * xs_[i];
      int64_t half = int64_t(1) << (cfg_.lr_shift - 1);
      int dw = int(prod >= 0 ? (prod + half) >> cfg_.lr_shift
                             : -((-prod + half) >> cfg_.lr_shift));
      int w = wbase_[i] + dw;
      wbase_[i] = std::max(-4096, std::min(4096, w));
    }
    if (sse_entry_) EntryUpdate(*sse_entry_, bit, 6);
  }

  void EndByte(const uint8_t* hist, size_t pos, uint8_t byte) {
    if (cfg_.use_match) {
      if (match_pred_ >= 0 && byte == match_pred_) { ++dbg_match_hit_;
        ++match_ptr_; ++match_len_;
      } else match_len_ = 0;
    }
    // Token-code tracking for dictionary/XML models.
    if ((cfg_.use_dict || cfg_.use_dyn_dict) && code_remaining_ > 0) {
      code_value_ = (code_value_ << 8) | byte;
      if (--code_remaining_ == 0) {
        prev_code_ = last_code_; last_code_ = code_value_; code_value_ = 0;
      }
    } else if ((cfg_.use_dict || cfg_.use_dyn_dict) && byte == 0x01) {
      code_remaining_ = cfg_.dict_code_width; code_value_ = 0;
    } else if (cfg_.use_xml && xml_code_next_) {
      prev_code_ = last_code_; last_code_ = 200000 + byte; xml_code_next_ = false;
    } else if (cfg_.use_xml && byte == 0x02) {
      xml_code_next_ = true;
    } else if (cfg_.use_xml && XmlSingleIndex(byte) >= 0) {
      prev_code_ = last_code_; last_code_ = 100000 + XmlSingleIndex(byte);
    }
    // Word state.
    if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z')) {
      uint8_t lc = byte | 32;
      word_hash_ = (word_hash_ ^ lc) * 16777619u;
      word_len_++;
    } else {
      if (word_len_ > 0) { prev_word_hash_ = word_hash_; }
      word_hash_ = 2166136261u;
      word_len_ = 0;
    }
    // Tag/structure state.
    if (byte == '<') { in_tag_ = true; tag_hash_ = 2166136261u; }
    else if (byte == '>') { in_tag_ = false; }
    else if (in_tag_) tag_hash_ = (tag_hash_ ^ byte) * 16777619u;
    // Column.
    col_ = byte == '\n' ? 0 : col_ + 1;
  }

 private:
  static int ByteClass(uint8_t b) {
    if (b >= 'a' && b <= 'z') return 1;
    if (b >= 'A' && b <= 'Z') return 2;
    if (b >= '0' && b <= '9') return 3;
    if (b == ' ' || b == '\n' || b == '\t') return 4;
    if (b == '<' || b == '>' || b == '/' || b == '=') return 5;
    if (b < 32) return 6;
    return 7;
  }
  static uint32_t MatchHash(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> 12;
  }
  Config cfg_;
  std::array<int, 4097> stretch_{};
  std::array<int, 8193> squash_{};
  std::vector<ModelTable> models_;
  int n_models_ = 0, n_inputs_ = 0;
  std::vector<int> weights_;
  std::vector<Entry> sse_;
  std::vector<int32_t> match_table_;
  const std::vector<uint16_t>* evie_ = nullptr;
  // per-byte state
  size_t pos_ = 0;
  uint8_t prev_ = 0;
  uint32_t order_hash_[13] = {};
  uint32_t sparse_hash_[4] = {};
  uint32_t word_ctx_ = 0, prevword_ctx_ = 0, tag_ctx_ = 0, col_ctx_ = 0;
  uint32_t word_hash_ = 2166136261u, prev_word_hash_ = 2166136261u;
  uint32_t tag_hash_ = 2166136261u;
  int word_len_ = 0, col_ = 0;
  int last_code_ = 0, prev_code_ = 0, code_remaining_ = 0, code_value_ = 0;
  bool xml_code_next_ = false;
  bool in_tag_ = false;
  size_t match_ptr_ = 0;
  int match_len_ = 0, match_pred_ = -1;
 public: long dbg_match_pred_ = 0, dbg_match_hit_ = 0; private:
  // per-bit state
  Entry* entries_[32] = {};
  int xs_[32] = {};
  int* wbase_ = nullptr;
  int p_mix_ = 2048;
  Entry* sse_entry_ = nullptr;
};

// ------------------------------------------------------------ EVIE probs
// Format "EVP1": magic[4], u64le byte_count, u32le scale(=4096),
// u32le reserved, then byte_count*8 u16le P(bit=1)*scale, bits MSB-first.
// An EVIE exporter computes bit-conditional probabilities from its byte
// distribution: for prefix bits b7..bk, P(next=1) = sum of P(byte) over
// completions with next bit 1, divided by sum over all completions.
static std::vector<uint16_t> LoadEvieProbs(const std::string& path, size_t expect_bytes) {
  auto d = ReadFile(path);
  if (d.size() < 20 || std::memcmp(d.data(), "EVP1", 4) != 0)
    throw std::runtime_error("bad EVIE prob file magic");
  uint64_t count; std::memcpy(&count, d.data() + 4, 8);
  uint32_t scale; std::memcpy(&scale, d.data() + 12, 4);
  if (scale != 4096) throw std::runtime_error("EVIE prob scale must be 4096");
  if (count != expect_bytes) throw std::runtime_error("EVIE prob count != input size");
  if (d.size() != 20 + count * 16) throw std::runtime_error("EVIE prob file size mismatch");
  std::vector<uint16_t> p(count * 8);
  std::memcpy(p.data(), d.data() + 20, count * 16);
  return p;
}
static void WriteEvieProbs(const std::string& path, const std::vector<uint16_t>& p) {
  std::vector<uint8_t> d(20 + p.size() * 2);
  std::memcpy(d.data(), "EVP1", 4);
  uint64_t count = p.size() / 8;
  std::memcpy(d.data() + 4, &count, 8);
  uint32_t scale = 4096, res = 0;
  std::memcpy(d.data() + 12, &scale, 4);
  std::memcpy(d.data() + 16, &res, 4);
  std::memcpy(d.data() + 20, p.data(), p.size() * 2);
  WriteFile(path, d);
}

// ------------------------------------------------------------ preprocessing
// v0.2 reversible layers in front of the mixer, each independently
// toggleable. Pipeline: input -> XML layer -> dictionary layer -> mixer.
// Inverse in reverse order. Marker bytes: 0x01 = dictionary token
// (LEB128 code, 0 = literal 0x01), 0x02 = XML token (1-byte code,
// 0 = literal 0x02, 0xF0 = digit-run BCD, 0xF1 = whitespace run).
// NOTE (EVIE interaction): preprocessing changes the byte stream, so
// EVIE EVP1 probabilities must be over the TRANSFORMED stream (count =
// transformed size), or preprocessing must be disabled for EVIE runs.
// EVIE trained on raw enwik9 will not match transformed bytes.
static const char* kXmlTokens[] = {
  // first 27: single-byte codes 0x03..0x1D (most frequent first)
  "[[", "]]", "''", "&quot;", "{{", "}}", "==", "&gt;", "&lt;", "&amp;",
  "''" "'", "http://", "[[Category:", "<text", "</text>", "====", "===",
  ".com", ".org", "[[File:", "[[Image:", "https://", "&apos;", "&nbsp;",
  "----", "{|", "|}",
  "</title>", "<title>", "<revision>", "</revision>", "<timestamp>",
  "</timestamp>", "<id>", "</id>", "<page>", "</page>", "<contributor>",
  // rest: two-byte codes 0x02, index+1
  "</contributor>",
  "<username>", "</username>", "<ip>", "</ip>",
  "<comment>", "</comment>", "<minor />", "<sha1>", "</sha1>",
  "<ns>", "</ns>", "<parentid>", "</parentid>",
  "<model>", "</model>", "<format>", "</format>", "<redirect",
  " xml:space=\"preserve\">", " bytes=\"", " title=\"", " />",
  "|-", "||", "www.", ".net", ".html",
  "\n\n", "  ", ".\n", ", ", ". ", " (", ") ", "=\"", "\">",
};
static const int kNumXmlTokens = int(sizeof(kXmlTokens)/sizeof(kXmlTokens[0]));
static const int kSingleByteTokens = 38;  // codes 0x03..0x1D, 0xF5..0xFF
static inline int XmlSingleCode(int ti) { return ti < 27 ? 0x03 + ti : 0xF5 + (ti - 27); }
static inline int XmlSingleIndex(uint8_t b) {
  if (b >= 0x03 && b < 0x03 + 27) return b - 0x03;
  if (b >= 0xF5) return 27 + (b - 0xF5);
  return -1;
}

static std::vector<uint8_t> XmlForward(const std::vector<uint8_t>& in, bool numbers) {
  std::vector<std::vector<int>> by_first(256);
  for (int i = 0; i < kNumXmlTokens; ++i) by_first[uint8_t(kXmlTokens[i][0])].push_back(i);
  for (auto& v : by_first)
    std::sort(v.begin(), v.end(), [](int a, int b){
      return std::strlen(kXmlTokens[a]) > std::strlen(kXmlTokens[b]); });
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    uint8_t b = in[i];
    if (b == 0x02 || XmlSingleIndex(b) >= 0) {
      out.push_back(0x02); out.push_back(0); out.push_back(b); ++i; continue;
    }
    bool matched = false;
    for (int ti : by_first[b]) {
      size_t L = std::strlen(kXmlTokens[ti]);
      if (i + L <= in.size() && std::memcmp(in.data()+i, kXmlTokens[ti], L) == 0) {
        if (ti < kSingleByteTokens) out.push_back(uint8_t(XmlSingleCode(ti)));
        else { out.push_back(0x02); out.push_back(uint8_t(ti + 1)); }
        i += L; matched = true; break;
      }
    }
    if (matched) continue;
    if (numbers && b >= '0' && b <= '9') {
      size_t j = i; while (j < in.size() && in[j] >= '0' && in[j] <= '9') ++j;
      size_t L = j - i;
      if (L >= 5 && L <= 200) {
        out.push_back(0x02); out.push_back(0xF0); out.push_back(uint8_t(L));
        for (size_t k = i; k < j; k += 2) {
          int hi = in[k] - '0';
          int lo = (k + 1 < j) ? in[k+1] - '0' : 0;
          out.push_back(uint8_t((hi << 4) | lo));
        }
        i = j; continue;
      }
    }
    if (b == ' ' || b == '\n' || b == '\t') {
      size_t j = i; while (j < in.size() && in[j] == b && j - i < 200) ++j;
      if (j - i >= 4) {
        out.push_back(0x02); out.push_back(0xF1);
        out.push_back(b); out.push_back(uint8_t(j - i));
        i = j; continue;
      }
    }
    out.push_back(b); ++i;
  }
  return out;
}
static std::vector<uint8_t> XmlInverse(const std::vector<uint8_t>& in) {
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    uint8_t b = in[i++];
    if (XmlSingleIndex(b) >= 0) {
      const char* t = kXmlTokens[XmlSingleIndex(b)];
      out.insert(out.end(), t, t + std::strlen(t));
      continue;
    }
    if (b != 0x02) { out.push_back(b); continue; }
    if (i >= in.size()) throw std::runtime_error("truncated XML token");
    uint8_t code = in[i++];
    if (code == 0) {
      if (i >= in.size()) throw std::runtime_error("truncated literal escape");
      out.push_back(in[i++]);
    }
    else if (code == 0xF0) {
      if (i >= in.size()) throw std::runtime_error("truncated digit run");
      int L = in[i++];
      int packed = (L + 1) / 2;
      if (i + size_t(packed) > in.size()) throw std::runtime_error("truncated BCD");
      for (int k = 0; k < L; ++k) {
        uint8_t byte = in[i + k/2];
        int d = (k % 2 == 0) ? (byte >> 4) : (byte & 15);
        if (d > 9) throw std::runtime_error("bad BCD digit");
        out.push_back(uint8_t('0' + d));
      }
      i += packed;
    } else if (code == 0xF1) {
      if (i + 1 >= in.size()) throw std::runtime_error("truncated ws run");
      uint8_t ch = in[i], cnt = in[i+1]; i += 2;
      out.insert(out.end(), cnt, ch);
    } else if (code >= 1 && code <= kNumXmlTokens) {
      const char* t = kXmlTokens[code - 1];
      out.insert(out.end(), t, t + std::strlen(t));
    } else throw std::runtime_error("bad XML token code");
  }
  return out;
}

// Dictionary: APXD file, entries in code order (code = index+1).
struct Dictionary {
  std::vector<std::string> entries;
  struct Node { int child = -1; int sibling = -1; int code = 0; uint8_t ch = 0; };
  std::vector<Node> nodes;
  int max_len = 0;
  void BuildTrie() {
    nodes.clear(); nodes.emplace_back();
    for (size_t idx = 0; idx < entries.size(); ++idx) {
      const std::string& w = entries[idx];
      max_len = std::max(max_len, int(w.size()));
      int node = 0;
      for (char ch : w) {
        int c = nodes[node].child, prev = -1;
        while (c != -1 && nodes[c].ch != uint8_t(ch)) { prev = c; c = nodes[c].sibling; }
        if (c == -1) {
          c = int(nodes.size());
          nodes.emplace_back();
          nodes[c].ch = uint8_t(ch);
          if (prev == -1) nodes[node].child = c; else nodes[prev].sibling = c;
        }
        node = c;
      }
      nodes[node].code = int(idx) + 1;
    }
  }
};
static Dictionary LoadDictionary(const std::string& path) {
  auto d = ReadFile(path);
  if (d.size() < 8 || std::memcmp(d.data(), "APXD", 4) != 0)
    throw std::runtime_error("bad dictionary magic");
  uint32_t count; std::memcpy(&count, d.data() + 4, 4);
  Dictionary dict; size_t pos = 8;
  for (uint32_t i = 0; i < count; ++i) {
    if (pos >= d.size()) throw std::runtime_error("truncated dictionary");
    int L = d[pos++];
    if (pos + L > d.size()) throw std::runtime_error("truncated dictionary entry");
    dict.entries.emplace_back(reinterpret_cast<const char*>(d.data() + pos), L);
    pos += L;
  }
  dict.BuildTrie();
  return dict;
}
static int DictCodeWidth(const Dictionary& d) { return d.entries.size() <= 65535 ? 2 : 3; }
static bool IsAlpha(uint8_t b) { return (b>='a'&&b<='z')||(b>='A'&&b<='Z'); }
static std::vector<uint8_t> DictForward(const std::vector<uint8_t>& in, const Dictionary& dict) {
  int width = DictCodeWidth(dict);
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    if (in[i] == 0x01) { out.push_back(0x01); out.insert(out.end(), width, 0); ++i; continue; }
    int node = 0, best_len = 0, best_code = 0;
    size_t maxl = std::min<size_t>(dict.max_len, in.size() - i);
    // boundary before: previous byte must not be a letter (unless the
    // entry itself starts with a non-letter, checked via first byte)
    bool prev_alpha = i > 0 && IsAlpha(in[i-1]);
    for (size_t L = 1; L <= maxl; ++L) {
      uint8_t ch = in[i + L - 1];
      int c = dict.nodes[node].child;
      while (c != -1 && dict.nodes[c].ch != ch) c = dict.nodes[c].sibling;
      if (c == -1) break;
      node = c;
      int code = dict.nodes[node].code;
      if (!code || int(L) <= 1 + width) continue;
      if (prev_alpha && IsAlpha(in[i])) continue;
      // boundary after: next byte must not be a letter unless entry
      // ends with a non-letter
      if (i + L < in.size() && IsAlpha(in[i+L]) && IsAlpha(in[i+L-1])) continue;
      best_len = int(L); best_code = code;
    }
    if (best_code) {
      out.push_back(0x01);
      for (int k = width - 1; k >= 0; --k)
        out.push_back(uint8_t((best_code >> (8*k)) & 255));
      i += best_len;
    } else { out.push_back(in[i]); ++i; }
  }
  return out;
}
static std::vector<uint8_t> DictInverse(const std::vector<uint8_t>& in, const Dictionary& dict) {
  int width = DictCodeWidth(dict);
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    uint8_t b = in[i++];
    if (b != 0x01) { out.push_back(b); continue; }
    if (i + width > in.size()) throw std::runtime_error("truncated dict code");
    int code = 0;
    for (int k = 0; k < width; ++k) code = (code << 8) | in[i++];
    if (code == 0) { out.push_back(0x01); continue; }
    if (code > int(dict.entries.size())) throw std::runtime_error("dict code out of range");
    const std::string& w = dict.entries[code - 1];
    out.insert(out.end(), w.begin(), w.end());
  }
  return out;
}

// Dynamic (adaptive) word dictionary: no counted dictionary file.
// A word (maximal [A-Za-z]{4,}) seen before is replaced by
// 0x01 + 2-byte BE insertion-order code; first occurrences are literal
// and inserted (cap 65535). Decoder mirrors insertions exactly.
static std::vector<uint8_t> DynDictForward(const std::vector<uint8_t>& in) {
  std::unordered_map<std::string,int> map;
  map.reserve(1<<17);
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    if (in[i] == 0x01) { out.push_back(0x01); out.push_back(0); out.push_back(0); ++i; continue; }
    if (IsAlpha(in[i])) {
      size_t j = i; while (j < in.size() && IsAlpha(in[j])) ++j;
      std::string w(reinterpret_cast<const char*>(in.data()+i), j-i);
      auto it = (j-i >= 4) ? map.find(w) : map.end();
      if (it != map.end()) {
        out.push_back(0x01);
        out.push_back(uint8_t(it->second >> 8));
        out.push_back(uint8_t(it->second & 255));
      } else {
        out.insert(out.end(), in.begin()+i, in.begin()+j);
        if (j-i >= 4 && map.size() < 65535)
          map.emplace(std::move(w), int(map.size()) + 1);
      }
      i = j; continue;
    }
    out.push_back(in[i]); ++i;
  }
  return out;
}
static std::vector<uint8_t> DynDictInverse(const std::vector<uint8_t>& in) {
  std::vector<std::string> words; words.reserve(1<<16);
  std::vector<uint8_t> out; out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    if (in[i] == 0x01) {
      if (i + 2 >= in.size()) throw std::runtime_error("truncated dyn code");
      int code = (in[i+1] << 8) | in[i+2]; i += 3;
      if (code == 0) { out.push_back(0x01); continue; }
      if (code > int(words.size())) throw std::runtime_error("dyn code out of range");
      const std::string& w = words[code-1];
      out.insert(out.end(), w.begin(), w.end());
      continue;
    }
    if (IsAlpha(in[i])) {
      size_t j = i; while (j < in.size() && IsAlpha(in[j])) ++j;
      out.insert(out.end(), in.begin()+i, in.begin()+j);
      if (j-i >= 4 && words.size() < 65535)
        words.emplace_back(reinterpret_cast<const char*>(in.data()+i), j-i);
      i = j; continue;
    }
    out.push_back(in[i]); ++i;
  }
  return out;
}

static std::vector<uint8_t> ApplyPreprocess(const std::vector<uint8_t>& in,
                                            const Config& cfg, const Dictionary* dict) {
  std::vector<uint8_t> cur = in;
  auto do_dict = [&]() {
    if (cfg.use_dyn_dict) cur = DynDictForward(cur);
    if (cfg.use_dict) {
      if (!dict) throw std::runtime_error("dictionary layer needs --dict");
      cur = DictForward(cur, *dict);
    }
  };
  if (cfg.dict_first) { do_dict(); if (cfg.use_xml) cur = XmlForward(cur, cfg.xml_numbers); }
  else { if (cfg.use_xml) cur = XmlForward(cur, cfg.xml_numbers); do_dict(); }
  return cur;
}
static std::vector<uint8_t> InversePreprocess(const std::vector<uint8_t>& in,
                                              const Config& cfg, const Dictionary* dict) {
  std::vector<uint8_t> cur = in;
  auto undo_dict = [&]() {
    if (cfg.use_dict) {
      if (!dict) throw std::runtime_error("archive needs dictionary (--dict)");
      cur = DictInverse(cur, *dict);
    }
    if (cfg.use_dyn_dict) cur = DynDictInverse(cur);
  };
  if (cfg.dict_first) { if (cfg.use_xml) cur = XmlInverse(cur); undo_dict(); }
  else { undo_dict(); if (cfg.use_xml) cur = XmlInverse(cur); }
  return cur;
}


// ------------------------------------------------------------ codec
// Archive: magic "APXM", u8 version=1, u8 config, u8 lr_shift, u8 reserved,
// u64le original size, payload.
static std::vector<uint8_t> Compress(const std::vector<uint8_t>& orig, const Config& cfg,
                                     const std::vector<uint16_t>* evie,
                                     const Dictionary* dict = nullptr) {
  if (dict) const_cast<Config&>(cfg).dict_code_width = DictCodeWidth(*dict);
  std::vector<uint8_t> in = ApplyPreprocess(orig, cfg, dict);
  Predictor pred(cfg);
  pred.SetEvieProbs(evie);
  RangeEncoder enc;
  for (size_t pos = 0; pos < in.size(); ++pos) {
    pred.BeginByte(in.data(), pos);
    int prefix = 1;
    for (int bitpos = 0; bitpos < 8; ++bitpos) {
      int bit = (in[pos] >> (7 - bitpos)) & 1;
      uint32_t p = pred.Predict(prefix, bitpos);
      enc.EncodeBit(bit, p);
      pred.Update(bit);
      prefix = (prefix << 1) | bit;
    }
    pred.EndByte(in.data(), pos, in[pos]);
  }
  if (std::getenv("MIXER_DEBUG") && pred.dbg_n_) {
    for (int i = 0; i < pred.n_inputs(); ++i)
      std::fprintf(stderr, "input %d loss %.4f bpb\n", i, pred.dbg_loss_[i] / pred.dbg_n_);
    std::fprintf(stderr, "mix loss %.4f bpb match_pred=%ld hit=%ld\n", pred.dbg_mix_ / pred.dbg_n_, pred.dbg_match_pred_, pred.dbg_match_hit_);
  }
  auto payload = enc.Flush();
  if (!cfg.use_dict && !cfg.use_xml && !cfg.use_dyn_dict) {
    std::vector<uint8_t> out(16);
    std::memcpy(out.data(), "APXM", 4);
    out[4] = 1; out[5] = cfg.Pack(); out[6] = uint8_t(cfg.lr_shift);
    out[7] = uint8_t(cfg.w_init | ((cfg.rate_bias + 1) << 6));
    uint64_t n0 = orig.size();
    std::memcpy(out.data() + 8, &n0, 8);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
  }
  // v2 header (32 B): magic, ver=2, config, lr_shift, w_init/rate_bias,
  // flags2 (bit0 dict, bit1 xml, bit2 xml_numbers), 3 reserved,
  // u64 original size @16, u64 transformed size @24, payload.
  std::vector<uint8_t> out(32);
  std::memcpy(out.data(), "APXM", 4);
  out[4] = 2; out[5] = cfg.Pack(); out[6] = uint8_t(cfg.lr_shift);
  out[7] = uint8_t(cfg.w_init | ((cfg.rate_bias + 1) << 6));
  out[8] = uint8_t((cfg.use_dict ? 1 : 0) | (cfg.use_xml ? 2 : 0) |
                   (cfg.xml_numbers ? 4 : 0) | (cfg.use_dyn_dict ? 8 : 0) |
                   (cfg.dict_first ? 16 : 0));
  uint64_t n = orig.size(), tn = in.size();
  std::memcpy(out.data() + 16, &n, 8);
  std::memcpy(out.data() + 24, &tn, 8);
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}
static std::vector<uint8_t> Decompress(const std::vector<uint8_t>& arc,
                                       const std::vector<uint16_t>* evie,
                                       const Dictionary* dict = nullptr) {
  if (arc.size() < 16 || std::memcmp(arc.data(), "APXM", 4) != 0)
    throw std::runtime_error("bad archive magic");
  Config cfg = Config::Unpack(arc[5], arc[6]);
  cfg.w_init = arc[7] & 63; cfg.rate_bias = int(arc[7] >> 6) - 1;
  uint64_t n = 0, tn = 0; size_t hdr = 0;
  if (arc[4] == 1) {
    std::memcpy(&n, arc.data() + 8, 8); tn = n; hdr = 16;
  } else if (arc[4] == 2) {
    if (arc.size() < 32) throw std::runtime_error("truncated v2 header");
    cfg.use_dict = arc[8] & 1; cfg.use_xml = arc[8] & 2;
    cfg.xml_numbers = arc[8] & 4; cfg.use_dyn_dict = arc[8] & 8;
    cfg.dict_first = arc[8] & 16;
    std::memcpy(&n, arc.data() + 16, 8);
    std::memcpy(&tn, arc.data() + 24, 8);
    hdr = 32;
  } else throw std::runtime_error("bad archive version");
  if (cfg.use_evie && !evie) throw std::runtime_error("archive needs EVIE probs");
  if (dict) cfg.dict_code_width = DictCodeWidth(*dict);
  Predictor pred(cfg);
  pred.SetEvieProbs(evie);
  RangeDecoder dec(arc.data() + hdr, arc.size() - hdr);
  std::vector<uint8_t> out;
  out.reserve(size_t(tn));
  for (uint64_t pos = 0; pos < tn; ++pos) {
    pred.BeginByte(out.data(), size_t(pos));
    int prefix = 1, byte = 0;
    for (int bitpos = 0; bitpos < 8; ++bitpos) {
      uint32_t p = pred.Predict(prefix, bitpos);
      int bit = dec.DecodeBit(p);
      pred.Update(bit);
      prefix = (prefix << 1) | bit;
      byte = (byte << 1) | bit;
    }
    out.push_back(uint8_t(byte));
    pred.EndByte(out.data(), size_t(pos), uint8_t(byte));
  }
  auto result = InversePreprocess(out, cfg, dict);
  if (result.size() != n) throw std::runtime_error("decoded size mismatch");
  return result;
}

// ------------------------------------------------------------ selftest
static int SelfTest() {
  int fails = 0;
  auto check = [&](const char* name, const std::vector<uint8_t>& data,
                   const Config& cfg, const std::vector<uint16_t>* evie = nullptr) {
    auto arc = Compress(data, cfg, evie);
    auto back = Decompress(arc, evie);
    bool ok = back == data;
    std::printf("%-28s in=%7zu arc=%7zu %s\n", name, data.size(), arc.size(),
                ok ? "OK" : "FAIL");
    if (!ok) ++fails;
  };
  Config full;
  check("empty", {}, full);
  check("one byte", {0x41}, full);
  check("zeros 100k", std::vector<uint8_t>(100000, 0), full);
  std::vector<uint8_t> rnd(100000);
  uint32_t s = 12345;
  for (auto& b : rnd) { s = s * 1664525u + 1013904223u; b = uint8_t(s >> 24); }
  check("random 100k", rnd, full);
  std::vector<uint8_t> text;
  const char* t = "<page><title>Test</title><text>The quick brown fox jumps "
                  "over the lazy dog. 0123456789 [[Link]] {{template|x=1}}\n</text></page>\n";
  while (text.size() < 200000) text.insert(text.end(), t, t + std::strlen(t));
  check("xml-ish text 200k", text, full);
  Config nomatch = full; nomatch.use_match = false;
  check("text no-match", text, nomatch);
  Config withsse = full; withsse.use_sse = true;
  check("text with-sse", text, withsse);
  Config small = full; small.small_models = true;
  check("text small-models", text, small);
  // Synthetic EVIE probs: oracle-leaning (0.9 toward true bit) and neutral.
  std::vector<uint16_t> oracle(text.size() * 8), neutral(text.size() * 8, 2048);
  for (size_t i = 0; i < text.size(); ++i)
    for (int b = 0; b < 8; ++b)
      oracle[i * 8 + b] = ((text[i] >> (7 - b)) & 1) ? 3686 : 410;
  Config ev = full; ev.use_evie = true;
  check("text evie-oracle-synth", text, ev, &oracle);
  check("text evie-neutral-synth", text, ev, &neutral);
  // v0.2 preprocessing layers
  Dictionary dict;
  dict.entries = {"the ", " the", "quick", "brown", "jumps", "over",
                  "lazy", "dog", "<page>", "</page>", "&quot;", "Test",
                  "template", "Link", "0123456789"};
  dict.BuildTrie();
  auto checkd = [&](const char* name, const std::vector<uint8_t>& data,
                    const Config& c) {
    auto arc = Compress(data, c, nullptr, &dict);
    auto back = Decompress(arc, nullptr, &dict);
    bool ok = back == data;
    std::printf("%-28s in=%7zu arc=%7zu %s\n", name, data.size(), arc.size(),
                ok ? "OK" : "FAIL");
    if (!ok) ++fails;
  };
  Config dcfg = full; dcfg.use_dict = true;
  Config xcfg = full; xcfg.use_xml = true; xcfg.xml_numbers = true;
  Config xncfg = xcfg; xncfg.xml_numbers = false;
  Config both = full; both.use_dict = true; both.use_xml = true;
  checkd("text dict", text, dcfg);
  checkd("text xml", text, xcfg);
  checkd("text xml-no-numbers", text, xncfg);
  checkd("text dict+xml", text, both);
  std::vector<uint8_t> edge = {0x01, 0x02, 0x01, 0x01, 0x02, 0x02};
  const char* e = " the thex xthe &quot;&amp;&#65; <page>broken</pag "
                  "123456789012345 2006-01-01T00:00:00Z    \n\n\n\n"
                  "[[Category:Foo]] {{t|x=1}} bold the";
  edge.insert(edge.end(), e, e + std::strlen(e));
  std::vector<uint8_t> edge_big = edge;
  for (int r = 0; r < 200; ++r) edge_big.insert(edge_big.end(), edge.begin(), edge.end());
  checkd("edge dict", edge_big, dcfg);
  checkd("edge xml", edge_big, xcfg);
  checkd("edge dict+xml", edge_big, both);
  checkd("edge empty dict+xml", {}, both);
  checkd("edge one-byte dict+xml", {0x01}, both);
  checkd("edge random dict+xml", rnd, both);
  Config dyn = full; dyn.use_dyn_dict = true;
  Config dynx = dyn; dynx.use_xml = true;
  checkd("text dyn-dict", text, dyn);
  checkd("text dyn-dict+xml", text, dynx);
  checkd("edge dyn-dict", edge_big, dyn);
  checkd("edge dyn-dict+xml", edge_big, dynx);

  std::printf(fails ? "SELFTEST FAIL (%d)\n" : "SELFTEST PASS\n", fails);
  return fails ? 1 : 0;
}

int main(int argc, char** argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "selftest") return SelfTest();
    if (argc < 4) {
      std::fprintf(stderr,
        "usage: mixer compress|decompress in out [--no-match] [--no-sse]\n"
        "       [--sse-w N] [--small] [--mixer-ctx 0|1|2] [--lr-shift N]\n"
        "       [--evie-probs file.evp]\n"
        "       mixer selftest\n");
      return 2;
    }
    std::string mode = argv[1], in_path = argv[2], out_path = argv[3];
    Config cfg;
    std::string evie_path, dict_path;
    for (int i = 4; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--no-match") cfg.use_match = false;
      else if (a == "--no-sse") cfg.use_sse = false;
      else if (a == "--sse") cfg.use_sse = true;
      else if (a == "--small") cfg.small_models = true;
      else if (a == "--sse-w" && i + 1 < argc) cfg.sse_w = std::stoi(argv[++i]);
      else if (a == "--mixer-ctx" && i + 1 < argc) cfg.mixer_ctx = std::stoi(argv[++i]);
      else if (a == "--lr-shift" && i + 1 < argc) cfg.lr_shift = std::stoi(argv[++i]);
      else if (a == "--w-init" && i + 1 < argc) cfg.w_init = std::stoi(argv[++i]);
      else if (a == "--rate-bias" && i + 1 < argc) cfg.rate_bias = std::stoi(argv[++i]);
      else if (a == "--evie-probs" && i + 1 < argc) evie_path = argv[++i];
      else if (a == "--dict" && i + 1 < argc) { dict_path = argv[++i]; cfg.use_dict = true; }
      else if (a == "--xml") cfg.use_xml = true;
      else if (a == "--dyn-dict") cfg.use_dyn_dict = true;
      else if (a == "--dict-first") cfg.dict_first = true;
      else if (a == "--xml-no-numbers") { cfg.use_xml = true; cfg.xml_numbers = false; }
      else if (a == "--xml-numbers") { cfg.use_xml = true; cfg.xml_numbers = true; }
      else throw std::runtime_error("unknown arg " + a);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto in = ReadFile(in_path);
    std::vector<uint8_t> out;
    Dictionary dict; const Dictionary* dictp = nullptr;
    if (!dict_path.empty()) { dict = LoadDictionary(dict_path); dictp = &dict; }
    if (mode == "transform" || mode == "inverse") {
      out = mode == "transform" ? ApplyPreprocess(in, cfg, dictp)
                                : InversePreprocess(in, cfg, dictp);
    } else if (mode == "compress") {
      std::vector<uint16_t> evie;
      const std::vector<uint16_t>* evp = nullptr;
      if (!evie_path.empty()) {
        size_t tn = ApplyPreprocess(in, cfg, dictp).size();
        evie = LoadEvieProbs(evie_path, tn);
        cfg.use_evie = true;
        evp = &evie;
      }
      out = Compress(in, cfg, evp, dictp);
    } else if (mode == "decompress") {
      std::vector<uint16_t> evie;
      const std::vector<uint16_t>* evp = nullptr;
      if (!evie_path.empty()) {
        uint64_t tn = 0;
        if (in.size() >= 32 && in[4] == 2) std::memcpy(&tn, in.data() + 24, 8);
        else if (in.size() >= 16) std::memcpy(&tn, in.data() + 8, 8);
        evie = LoadEvieProbs(evie_path, size_t(tn));
        evp = &evie;
      }
      out = Decompress(in, evp, dictp);
    } else throw std::runtime_error("unknown mode " + mode);
    WriteFile(out_path, out);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "%s in=%zu out=%zu bpb=%.4f time=%.2fs\n", mode.c_str(),
                 in.size(), out.size(),
                 mode == "compress" && !in.empty() ? 8.0 * out.size() / in.size() : 0.0, sec);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

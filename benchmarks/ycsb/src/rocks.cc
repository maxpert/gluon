// A thin C interface to RocksDB, one call per operation. Reads of table files
// are counted in a wrapper of the file system, at the same place where
// CountingFs counts those of Gluon: one per read call, with its bytes.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/file_system.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/options.h>
#include <rocksdb/table.h>
#include <rocksdb/table_properties.h>
#include <rocksdb/write_batch.h>
using namespace rocksdb;

static thread_local uint64_t t_reads = 0, t_bytes = 0;
static std::atomic<uint64_t> g_written{0};

struct CountingFile : FSRandomAccessFileOwnerWrapper {
  using FSRandomAccessFileOwnerWrapper::FSRandomAccessFileOwnerWrapper;
  IOStatus Read(uint64_t off, size_t n, const IOOptions& o, Slice* r, char* buf,
                IODebugContext* d) const override {
    t_reads += 1;
    t_bytes += n;
    return target()->Read(off, n, o, r, buf, d);
  }
  IOStatus MultiRead(FSReadRequest* q, size_t n, const IOOptions& o, IODebugContext* d) override {
    t_reads += n;
    for (size_t i = 0; i < n; i++) t_bytes += q[i].len;
    return target()->MultiRead(q, n, o, d);
  }
};
struct CountingWriter : FSWritableFileOwnerWrapper {
  using FSWritableFileOwnerWrapper::FSWritableFileOwnerWrapper;
  IOStatus Append(const Slice& d, const IOOptions& o, IODebugContext* c) override {
    g_written += d.size();
    return FSWritableFileOwnerWrapper::Append(d, o, c);
  }
  IOStatus Append(const Slice& d, const IOOptions& o, const DataVerificationInfo& v,
                  IODebugContext* c) override {
    g_written += d.size();
    return FSWritableFileOwnerWrapper::Append(d, o, v, c);
  }
  IOStatus PositionedAppend(const Slice& d, uint64_t at, const IOOptions& o,
                            IODebugContext* c) override {
    g_written += d.size();
    return FSWritableFileOwnerWrapper::PositionedAppend(d, at, o, c);
  }
  IOStatus PositionedAppend(const Slice& d, uint64_t at, const IOOptions& o,
                            const DataVerificationInfo& v, IODebugContext* c) override {
    g_written += d.size();
    return FSWritableFileOwnerWrapper::PositionedAppend(d, at, o, v, c);
  }
};
struct CountingFs : FileSystemWrapper {
  using FileSystemWrapper::FileSystemWrapper;
  const char* Name() const override { return "CountingFs"; }
  IOStatus NewRandomAccessFile(const std::string& f, const FileOptions& o,
                               std::unique_ptr<FSRandomAccessFile>* r, IODebugContext* d) override {
    std::unique_ptr<FSRandomAccessFile> file;
    IOStatus s = target()->NewRandomAccessFile(f, o, &file, d);
    if (s.ok()) r->reset(new CountingFile(std::move(file)));
    return s;
  }
  IOStatus NewWritableFile(const std::string& f, const FileOptions& o,
                           std::unique_ptr<FSWritableFile>* r, IODebugContext* d) override {
    std::unique_ptr<FSWritableFile> file;
    IOStatus s = target()->NewWritableFile(f, o, &file, d);
    if (s.ok()) r->reset(new CountingWriter(std::move(file)));
    return s;
  }
};

struct Rk {
  std::unique_ptr<Env> env;
  DB* db = nullptr;
};
struct RkReader {
  DB* db;
  ReadOptions options;  // Defaults: checksums verified, automatic readahead.
  PinnableSlice one;
  Slice lo;
  std::unique_ptr<Iterator> it;
  bool first = false;
};

static int fail(const Status& s) {
  fprintf(stderr, "rocksdb: %s\n", s.ToString().c_str());
  return -1;
}
static int done(const Status& s) { return s.ok() ? 0 : fail(s); }
static Slice slice(const uint8_t* p, size_t n) { return Slice((const char*)p, n); }

extern "C" {
struct RkConfig {
  int codec;                     // 0 none, 1 LZ4, 2 ZSTD level 1; the same on every level
  int interpolate;               // interpolating search of the index
  int threads;                   // of the background work and of the compression
  uint64_t memtable, table, base;  // bytes; base: the first level
};

Rk* rk_open(const char* path, const RkConfig* c) {
  auto* k = new Rk;
  k->env = NewCompositeEnv(std::make_shared<CountingFs>(FileSystem::Default()));
  Options o;
  o.env = k->env.get();
  o.create_if_missing = true;
  o.use_direct_reads = true;
  o.use_direct_io_for_flush_and_compaction = true;
  o.compression = c->codec == 0 ? kNoCompression : c->codec == 2 ? kZSTD : kLZ4Compression;
  if (c->codec == 2) o.compression_opts.level = 1;
  o.compression_opts.parallel_threads = c->threads;
  o.write_buffer_size = c->memtable;
  o.max_write_buffer_number = 3;  // One that is written to and two that wait, as in Gluon.
  o.target_file_size_base = c->table;
  o.max_bytes_for_level_base = c->base;
  o.level_compaction_dynamic_level_bytes = false;  // Levels sized from the top, as in Gluon.
  o.level0_file_num_compaction_trigger = 4;
  o.max_background_jobs = std::max(2, c->threads);
  o.max_subcompactions = c->threads;
  BlockBasedTableOptions t;
  t.block_size = 4096;
  t.filter_policy.reset(NewBloomFilterPolicy(11));
  t.whole_key_filtering = true;
  t.data_block_index_type = BlockBasedTableOptions::kDataBlockBinaryAndHash;
  t.block_restart_interval = 1;
  t.separate_key_value_in_data_block = true;
  if (c->interpolate) t.index_block_search_type = BlockBasedTableOptions::kInterpolation;
  t.cache_index_and_filter_blocks = false;  // Held by the open table.
  t.no_block_cache = true;
  o.table_factory.reset(NewBlockBasedTableFactory(t));
  std::unique_ptr<DB> db;
  Status s = DB::Open(o, path, &db);
  if (!s.ok()) {
    fail(s);
    delete k;
    return nullptr;
  }
  k->db = db.release();
  return k;
}
int rk_close(Rk* k) {
  Status s = k->db->Close();
  delete k->db;
  delete k;
  return done(s);
}
// `n` rows as one batch. The log is written, not synced, here and below.
int rk_put_all(Rk* k, size_t n, const uint8_t* const* keys, const size_t* key_lens,
               const uint8_t* const* vals, const size_t* lens) {
  WriteBatch b;
  for (size_t i = 0; i < n; i++) b.Put(slice(keys[i], key_lens[i]), slice(vals[i], lens[i]));
  return done(k->db->Write(WriteOptions(), &b));
}
int rk_put(Rk* k, const uint8_t* key, size_t kn, const uint8_t* val, size_t len) {
  return done(k->db->Put(WriteOptions(), k->db->DefaultColumnFamily(), slice(key, kn), slice(val, len)));
}
int rk_flush(Rk* k) { return done(k->db->Flush(FlushOptions())); }
// Until no flush and no compaction is waiting or running, and until the files
// that nothing needs are deleted.
int rk_wait(Rk* k) {
  WaitForCompactOptions o;
  o.wait_for_purge = true;
  return done(k->db->WaitForCompact(o));
}
// Everything into the last level. kForceOptimized: tables that this call has
// just written there are not written a second time.
int rk_compact(Rk* k) {
  CompactRangeOptions c;
  c.bottommost_level_compaction = BottommostLevelCompaction::kForceOptimized;
  return done(k->db->CompactRange(c, nullptr, nullptr));
}
// Rows of each level that has tables, at most `n` levels; returns their number.
size_t rk_levels(Rk* k, uint64_t* rows, size_t n) {
  ColumnFamilyMetaData m;
  k->db->GetColumnFamilyMetaData(&m);
  size_t used = 0;
  for (auto& l : m.levels) {
    if (l.files.empty() || used == n) continue;
    rows[used] = 0;
    for (auto& f : l.files) rows[used] += f.num_entries;
    used++;
  }
  return used;
}
// The different names of the compression in the properties of all tables, with
// spaces between them; returns the length, at most `n`.
size_t rk_compression(Rk* k, uint8_t* b, size_t n) {
  TablePropertiesCollection all;
  Status s = k->db->GetPropertiesOfAllTables(&all);
  if (!s.ok()) fail(s);
  std::set<std::string> names;
  for (auto& f : all) names.insert(f.second->compression_name);
  std::string text;
  for (auto& x : names) text += (text.empty() ? "" : " ") + x;
  n = std::min(n, text.size());
  memcpy(b, text.data(), n);
  return n;
}
uint64_t rk_written() { return g_written; }
void rk_thread_reads(uint64_t* reads, uint64_t* bytes) {
  *reads = t_reads;
  *bytes = t_bytes;
}

RkReader* rk_reader(Rk* k) {
  auto* r = new RkReader;
  r->db = k->db;
  return r;
}
void rk_reader_free(RkReader* r) { delete r; }
// 1 found, 0 absent, -1 error. The value stays valid until the reader's next call.
int rk_get(RkReader* r, const uint8_t* key, size_t kn, const uint8_t** v, size_t* n) {
  r->one.Reset();
  Status s = r->db->Get(r->options, r->db->DefaultColumnFamily(), slice(key, kn), &r->one);
  if (s.ok()) {
    *v = (const uint8_t*)r->one.data();
    *n = r->one.size();
    return 1;
  }
  return s.IsNotFound() ? 0 : fail(s);
}
// A new iterator from `lo` on, without an end.
void rk_iter_open(RkReader* r, const uint8_t* lo, size_t n) {
  r->lo = slice(lo, n);
  r->it.reset(r->db->NewIterator(r->options));
  r->first = true;
}
// The next row: 1, or 0 at the end, -1 on an error.
int rk_iter_step(RkReader* r, const uint8_t** k, size_t* kn, const uint8_t** v, size_t* vn) {
  Iterator* it = r->it.get();
  if (r->first) {
    r->first = false;
    it->Seek(r->lo);
  } else {
    it->Next();
  }
  if (!it->Valid()) return it->status().ok() ? 0 : fail(it->status());
  Slice key = it->key(), val = it->value();
  *k = (const uint8_t*)key.data();
  *kn = key.size();
  *v = (const uint8_t*)val.data();
  *vn = val.size();
  return 1;
}
void rk_iter_end(RkReader* r) { r->it.reset(); }
}

// SPDX-License-Identifier: BSD-2-Clause-Patent
// Many small pieces go into one atlas texture, as MapKit writes its letters and icons: a buffer with tight rows to any place in the page,
// then a border of one pixel around the piece, copied inside the same page from its empty first row and column; and pieces that move from page to
// page. The test plays the GPU: it runs the copies of the command stream on the memory of the driver, with the rules of gen8, and compares
// the pages with what a plain copy gives. The same for copies whose pixels overlap, and for reads into a buffer. A copy the driver refuses must
// not take the other copies of its command buffer with it. It also stops when two copies of different formats meet in one cache line without a flush
// between them, because the color cache keeps one copy of the line for each format, and when a copy reads a line whose newest bytes are in a cache.
// Arguments: ROUNDS SEED.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_set_gpu(void (*gpu)(const uint32_t *words, uint32_t count));
extern "C" uint64_t nm_v2_host_test_memory(id<MTLResource> r, void **cpu, uint64_t *bytes);

static int sFailed;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

// The memory: what the CPU can see is the driver's own, the rest is ours. Anything else (staging) is found by its address in the commands.
struct Range { uint64_t bytes; uint8_t *at; };
static std::map<uint64_t, Range> sMemory;
static std::vector<std::vector<uint8_t>> sOwn;
static std::string sWrong;           // the first thing the GPU could not do
static std::map<std::string, int> sPaths;
static void wrong(const std::string &w) { if (sWrong.empty()) sWrong = w; }
static std::map<uint64_t, Range> sStaging;  // of this command stream
static uint8_t *at(uint64_t va, uint64_t bytes, bool write = false) {
    auto it = sMemory.upper_bound(va);
    if (it != sMemory.begin() && (--it, va + bytes <= it->first + it->second.bytes)) return it->second.at + (va - it->first);
    it = sStaging.upper_bound(va);
    if (it != sStaging.begin() && (--it, va + bytes <= it->first + it->second.bytes)) return it->second.at + (va - it->first);
    if (write) {
        const uint64_t base = va & ~0xfffull, room = 1 << 20;
        sOwn.emplace_back(room);
        sStaging[base] = {room, sOwn.back().data()};
        return sOwn.back().data() + (va - base);
    }
    char b[80];
    snprintf(b, sizeof b, "no memory at 0x%llx", (unsigned long long)va);
    wrong(b);
    static uint8_t none[1 << 16];
    return none;
}
static void own(id<MTLResource> r) {
    void *cpu = nullptr;
    uint64_t bytes = 0;
    const uint64_t va = nm_v2_host_test_memory(r, &cpu, &bytes);
    if (!cpu) { sOwn.emplace_back(bytes); cpu = sOwn.back().data(); }
    sMemory[va] = {bytes, (uint8_t *)cpu};
}

static uint32_t formatBytes(uint32_t f) {
    switch (f) {
        case 0x03: case 0x02: case 0x04: case 0x05: case 0x06: return 1;                      // 8 bits
        case 0x0f: case 0x10: case 0x11: case 0x12: return 2;                                 // 8 8
        case 0x15: case 0x16: case 0x17: case 0x18: case 0x19: return 2;                      // 16
        case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: return 4;                      // 8 8 8 8
        case 0x4a: case 0x4b: case 0x4c: return 4;                                            // 32
        case 0x67: case 0x68: case 0x69: return 8;                                            // 32 32
        case 0x82: case 0x83: case 0x84: return 16;                                           // 32 32 32 32
        default: return 0;
    }
}
static std::map<uint64_t, uint32_t> sLines;      // what the color cache may hold: line and format
static const uint32_t kCp = 0x100;
// Where the newest bytes of a line are. A blit writes into the color cache and reads through the texture cache, the CP writes and reads memory. What a
// blit wrote is in memory after a clean of the color cache and a wait for idle; what the CP wrote, after a wait for its writes. The texture cache
// keeps the lines it has read until it is invalidated: a line written since then is old there. One blit may read and write different texels of a line.
static std::set<uint64_t> sInColor, sInCp, sInTexture, sOld;
static bool sClean;
static void moved(uint64_t va, uint64_t bytes, bool write, bool cp) {
    for (uint64_t l = va >> 6; l <= (va + bytes - 1) >> 6; ++l) {
        const char *w = nullptr;
        if (cp ? sInColor.count(l) : !write && sInColor.count(l)) w = "a line is still in the color cache";
        else if (!cp && sInCp.count(l)) w = "a line the CP has not finished";
        else if (!cp && !write && sOld.count(l)) w = "the texture cache has an old line";
        if (w) { char b[120]; snprintf(b, sizeof b, "%s when %s %s it", w, cp ? "the CP" : "a blit", write ? "writes" : "reads"); wrong(b); }
        if (!write) { if (!cp) sInTexture.insert(l); continue; }
        (cp ? sInCp : sInColor).insert(l);
        if (sInTexture.count(l)) sOld.insert(l);
    }
}
static void touched(uint64_t va, uint64_t bytes, uint32_t format) {
    for (uint64_t l = va >> 6; l <= (va + bytes - 1) >> 6; ++l) {
        const auto it = format == kCp ? sLines.find(l) : sLines.emplace(l, format).first;   // what the CP writes does not go through the color cache
        if (it != sLines.end() && it->second != format) {
            char b[120];
            snprintf(b, sizeof b, "formats 0x%x and 0x%x in one cache line without a flush", it->second, format);
            wrong(b);
        }
    }
}
static void blit(const std::map<uint32_t, uint32_t> &r) {
    const auto reg = [&](uint32_t a) { const auto it = r.find(a); return it == r.end() ? 0u : it->second; };
    const uint32_t srcInfo = reg(0xb2c0), dstInfo = reg(0x8c17), format = srcInfo & 0xff, out = dstInfo & 0xff, bpp = formatBytes(format);
    const uint64_t src = reg(0xb2c2) | (uint64_t)reg(0xb2c3) << 32, dst = reg(0x8c18) | (uint64_t)reg(0x8c19) << 32;
    const uint32_t srcPitch = reg(0xb2c4) >> 3, dstPitch = (reg(0x8c1a) & 0xffff) << 6, type = reg(0xb2d2) >> 29;
    char b[200];
    if (!bpp || formatBytes(out) != bpp) { snprintf(b, sizeof b, "a blit with the formats 0x%x 0x%x", format, out); wrong(b); return; }
    if ((srcInfo >> 8 & 3) || (dstInfo >> 8 & 3)) { wrong("a tiled blit"); return; }
    if (type == 5 ? src % bpp || srcPitch % bpp : (src & 63) || (srcPitch & 63)) wrong("a source gen8 cannot read");
    if (reg(0xb2d2) >> 16 & 0x3f) wrong("a start offset, which gen8 does not have");
    if (dst & 63) wrong("a target gen8 cannot write");
    const uint32_t tl = reg(0x8505), br = reg(0x8506), x0 = tl & 0x3fff, y0 = tl >> 16 & 0x3fff, x1 = br & 0x3fff, y1 = br >> 16 & 0x3fff;
    const int32_t sx = (int32_t)reg(0x8501) >> 8, sy = (int32_t)reg(0x8503) >> 8;
    const uint64_t row = (uint64_t)(x1 - x0 + 1) * bpp;
    snprintf(b, sizeof b, "blit %u B%s", bpp, type == 5 ? " from a buffer" : "");
    ++sPaths[b];
    for (uint32_t y = y0; y <= y1; ++y) moved(src + (uint64_t)(sy + (int32_t)(y - y0)) * srcPitch + (uint64_t)sx * bpp, row, false, false);
    for (uint32_t y = y0; y <= y1; ++y) moved(dst + (uint64_t)y * dstPitch + (uint64_t)x0 * bpp, row, true, false);
    for (uint32_t y = y0; y <= y1; ++y) {
        const uint64_t to = dst + (uint64_t)y * dstPitch + (uint64_t)x0 * bpp;
        touched(to, row, out);
        uint8_t *const target = at(to, row, true);
        memmove(target, at(src + (uint64_t)(sy + (int32_t)(y - y0)) * srcPitch + (uint64_t)sx * bpp, row), row);
    }
}
static void gpu(const uint32_t *w, uint32_t count) {
    if (!w) { wrong("the command stream could not be written"); return; }
    std::map<uint32_t, uint32_t> regs;
    sLines.clear();
    sStaging.clear();
    sInColor.clear(); sInCp.clear(); sInTexture.clear(); sOld.clear();
    sClean = false;
    for (uint32_t i = 0; i < count;) {
        const uint32_t type = w[i] >> 28, n = type == 7 ? w[i] & 0x3fff : w[i] & 0x7f, op = w[i] >> 16 & 0x7f;
        const uint32_t *p = w + i + 1;
        if (type == 4) for (uint32_t k = 0; k < n; ++k) regs[(w[i] >> 8 & 0x3ffff) + k] = p[k];
        else if (type != 7) { wrong("not a packet"); return; }
        else if (op == 0x2c) blit(regs);
        else if (op == 0x46) {
            const uint32_t event = p[0] & 0xff;
            if (event == 25) sLines.clear();                                                  // the color cache is thrown away (after a clean)
            if (event == 33 || event == 29) sClean = true;                                    // the color cache is cleaned
            if (event == 51 || event == 50) { sInTexture.clear(); sOld.clear(); }             // the texture cache is thrown away
        } else if (op == 0x26) { if (sClean) sInColor.clear(); sClean = false; }              // wait for idle
        else if (op == 0x12) sInCp.clear();                                                   // wait for the CP's writes
        else if (op == 0x75) {
            const uint64_t from = p[1] | (uint64_t)p[2] << 32, to = p[3] | (uint64_t)p[4] << 32;
            ++sPaths["memcpy"];
            touched(to, p[0] * 4ull, kCp);
            moved(from, p[0] * 4ull, false, true);
            moved(to, p[0] * 4ull, true, true);
            memmove(at(to, p[0] * 4ull), at(from, p[0] * 4ull), p[0] * 4ull);
        } else if (op == 0x73) {
            const uint64_t to = p[1] | (uint64_t)p[2] << 32, from = p[3] | (uint64_t)p[4] << 32, bytes = p[0] >> 29 & 1 ? 8 : 4;
            ++sPaths["mem to mem"];
            touched(to, bytes, kCp);
            moved(from, bytes, false, true);
            moved(to, bytes, true, true);
            memmove(at(to, bytes), at(from, bytes), bytes);
        }
        i += n + 1;
    }
}

struct Page {
    id<MTLTexture> t;
    NSUInteger w, h, bpp;
    std::vector<uint8_t> want;
    void put(NSUInteger x, NSUInteger y, NSUInteger cw, NSUInteger ch, const uint8_t *from, size_t pitch) {
        for (NSUInteger r = 0; r < ch; ++r) memmove(&want[((y + r) * w + x) * bpp], from + r * pitch, cw * bpp);
    }
};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableArray *sKeep;       // no page gets the memory of an earlier one, which may have a CPU mapping

static void round_(uint32_t seed, bool rg, MTLStorageMode mode, const std::string &name) {
    std::mt19937 rnd(seed);
    const auto r = [&](uint32_t a, uint32_t b) { return a + (uint32_t)(rnd() % (b - a + 1)); };
    sMemory.clear(); sOwn.clear(); sWrong.clear(); sPaths.clear();
    Page pages[2];
    for (Page &p : pages) {
        p.w = 1024; p.h = 512; p.bpp = rg ? 2 : 4;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:rg ? MTLPixelFormatRG8Unorm : MTLPixelFormatRGBA8Unorm
                                                                                     width:p.w height:p.h mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = mode;
        p.t = [dev newTextureWithDescriptor:d];
        [sKeep addObject:p.t];
        own(p.t);
        p.want.assign(p.w * p.h * p.bpp, 0);
    }
    void *pageCpu = nullptr;
    uint64_t pageBytes = 0;
    nm_v2_host_test_memory(pages[0].t, &pageCpu, &pageBytes);
    struct Piece { NSUInteger x, y, w, h; };
    std::vector<Piece> pieces;
    NSMutableArray *keep = [NSMutableArray array];
    NSUInteger x = 1, y = 1, shelf = 0;
    bool full = false;
    struct Read { id<MTLBuffer> b; std::vector<uint8_t> want; };
    std::vector<Read> reads;
    NSError *error = nil;
    while (!full) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (uint32_t n = r(1, 12); n && !full; --n) {
            const NSUInteger w = rg ? r(3, 48) : r(16, 80), h = rg ? r(3, 48) : r(16, 80);
            if (x + w + 2 > pages[0].w) { x = 1; y += shelf; shelf = 0; }
            if (y + h + 2 > pages[0].h) { full = true; break; }
            const NSUInteger bpp = pages[0].bpp, pitch = w * bpp;
            id<MTLBuffer> b = [dev newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
            own(b);
            [keep addObject:b];
            uint8_t *c = (uint8_t *)b.contents;
            for (NSUInteger i = 0; i < pitch * h; ++i) c[i] = (uint8_t)(1 + rnd() % 255);
            const Piece p = {x + 1, y + 1, w, h};
            Page &g = pages[0];
            [e copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:pitch sourceBytesPerImage:pitch * h sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:g.t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(p.x, p.y, 0)];
            g.put(p.x, p.y, w, h, c, pitch);
            const std::vector<uint8_t> zero((w + h + 4) * bpp);
            const Piece border[4] = {{p.x - 1, p.y - 1, 1, h + 2}, {p.x + w, p.y - 1, 1, h + 2}, {p.x - 1, p.y - 1, w + 2, 1}, {p.x - 1, p.y + h, w + 2, 1}};
            for (const Piece &q : border) {
                [e copyFromTexture:g.t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(q.w, q.h, 1)
                         toTexture:g.t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(q.x, q.y, 0)];
                g.put(q.x, q.y, q.w, q.h, zero.data(), q.w * bpp);
            }
            if (r(0, 3) == 0) {   // it moves to the other page
                const NSUInteger mx = r(0, (uint32_t)(g.w - w)), my = r(0, (uint32_t)(g.h - h));
                [e copyFromTexture:g.t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(p.x, p.y, 0) sourceSize:MTLSizeMake(w, h, 1)
                         toTexture:pages[1].t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(mx, my, 0)];
                pages[1].put(mx, my, w, h, c, pitch);
            }
            if (r(0, 7) == 0) {   // pixels of the other page move a little, over themselves
                Page &o = pages[1];
                const NSUInteger fx = r(8, (uint32_t)(o.w - w - 8)), fy = r(8, (uint32_t)(o.h - h - 8)), tx = fx + r(0, 16) - 8, ty = fy + r(0, 16) - 8;
                std::vector<uint8_t> was(w * h * bpp);
                for (NSUInteger l = 0; l < h; ++l) memcpy(&was[l * w * bpp], &o.want[((fy + l) * o.w + fx) * bpp], w * bpp);
                [e copyFromTexture:o.t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(fx, fy, 0) sourceSize:MTLSizeMake(w, h, 1)
                         toTexture:o.t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(tx, ty, 0)];
                o.put(tx, ty, w, h, was.data(), w * bpp);
            }
            if (r(0, 7) == 0) {   // a piece is read back
                const NSUInteger first = r(0, 5) * bpp;
                Read d = {[dev newBufferWithLength:first + w * h * bpp options:MTLResourceStorageModeShared], std::vector<uint8_t>(first + w * h * bpp)};
                own(d.b);
                for (NSUInteger l = 0; l < h; ++l) memcpy(&d.want[first + l * w * bpp], &g.want[((p.y + l) * g.w + p.x) * bpp], w * bpp);
                [e copyFromTexture:g.t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(p.x, p.y, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:d.b destinationOffset:first destinationBytesPerRow:w * bpp destinationBytesPerImage:w * h * bpp];
                reads.push_back(d);
            }
            pieces.push_back(p);
            x += w + 2;
            shelf = MAX(shelf, h + 2);
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error && !error) error = cb.error;
    }
    size_t badReads = 0;
    for (const Read &d : reads) badReads += memcmp(d.b.contents, d.want.data(), d.want.size()) != 0;
    size_t bad = 0, badBytes = 0;
    std::string first;
    for (int k = 0; k < 2; ++k) {
        const Page &p = pages[k];
        void *cpu;
        uint64_t bytes;
        const uint64_t va = nm_v2_host_test_memory(p.t, &cpu, &bytes);
        const uint8_t *have = sMemory[va].at;
        const size_t pitch = p.w * p.bpp;
        std::vector<bool> off(p.w * p.h);
        for (NSUInteger yy = 0; yy < p.h; ++yy) for (NSUInteger xx = 0; xx < p.w; ++xx)
            if (memcmp(have + yy * pitch + xx * p.bpp, &p.want[(yy * p.w + xx) * p.bpp], p.bpp)) { off[yy * p.w + xx] = true; ++badBytes; }
        if (k == 0) for (const Piece &q : pieces) {
            size_t n = 0;
            for (NSUInteger yy = q.y; yy < q.y + q.h; ++yy) for (NSUInteger xx = q.x; xx < q.x + q.w; ++xx) n += off[yy * p.w + xx];
            if (n && first.empty()) first = "first piece " + std::to_string(q.w) + "x" + std::to_string(q.h) + " at " + std::to_string(q.x) + "," + std::to_string(q.y) + ": " +
                std::to_string(n) + " of " + std::to_string(q.w * q.h) + " pixels";
            bad += n != 0;
        }
    }
    std::string paths;
    for (const auto &[k, n] : sPaths) paths += (paths.empty() ? "" : ", ") + k + " x" + std::to_string(n);
    const bool ok = !badBytes && !badReads && sWrong.empty() && !error;
    check(name + ", " + std::to_string(pieces.size()) + " pieces, " + (mode == MTLStorageModePrivate && !pageCpu ? "page not mapped" : "page mapped") + " (" + paths + ")", ok);
    if (!ok) printf("  %zu pieces, %zu pixels and %zu reads wrong. %s\n  GPU: %s\n  command buffer: %s\n", bad, badBytes, badReads, first.c_str(), sWrong.c_str(),
                    error ? error.localizedDescription.UTF8String : "no error");
}

// Blocks of 4x4 pixels: from a buffer, to another texture and back into a buffer, at any block, also from a byte that is not aligned, and sizes that do
// not fill their last blocks. Half of them in the smaller levels, if there are any, and in any slice of an array. Also level 0 of a whole slice, from
// one texture to the other and from one that has no smaller levels; the smaller levels must stay as they are.
static void blocks(uint32_t seed, MTLPixelFormat format, NSUInteger bytes, MTLStorageMode mode, NSUInteger levels, NSUInteger slices, const std::string &name) {
    std::mt19937 rnd(seed);
    const auto r = [&](NSUInteger a, NSUInteger b) { return a + rnd() % (b - a + 1); };
    sMemory.clear(); sOwn.clear(); sWrong.clear(); sPaths.clear();
    const NSUInteger w = 256, h = 128;
    id<MTLTexture> t[2];
    std::vector<uint8_t> want[2][3][4];
    for (int k = 0; k < 2; ++k) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:levels > 1];
        d.mipmapLevelCount = levels;
        if (slices > 1) { d.textureType = MTLTextureType2DArray; d.arrayLength = slices; }
        d.storageMode = mode;
        t[k] = [dev newTextureWithDescriptor:d];
        [sKeep addObject:t[k]];
        own(t[k]);
        for (NSUInteger s = 0; s < slices; ++s) for (NSUInteger l = 0; l < levels; ++l) want[k][s][l].assign((w / 4 >> l) * (h / 4 >> l) * bytes, 0);
    }
    using List = NSUInteger[];
    struct Read { id<MTLBuffer> b; NSUInteger first, pitch, row, rows; std::vector<uint8_t> want; };
    std::vector<Read> reads;
    const NSUInteger all = w / 4 * (h / 4) * bytes;
    MTLTextureDescriptor *one = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    one.storageMode = mode;
    id<MTLTexture> flat = [dev newTextureWithDescriptor:one];
    id<MTLBuffer> flatBytes = [dev newBufferWithLength:all options:MTLResourceStorageModeShared];
    [sKeep addObject:flat]; [sKeep addObject:flatBytes];
    own(flat); own(flatBytes);
    for (NSUInteger i = 0; i < all; ++i) ((uint8_t *)flatBytes.contents)[i] = (uint8_t)(1 + rnd() % 255);
    NSMutableArray *keep = [NSMutableArray array];
    NSError *error = nil;
    for (int round = 0; round < 12; ++round) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (NSUInteger n = r(1, 6); n; --n) {
            const NSUInteger level = levels == 1 || r(0, 1) ? 0 : r(1, levels - 1), bw = w / 4 >> level, bh = h / 4 >> level;
            const NSUInteger cx = r(1, std::min<NSUInteger>(20, bw)), cy = r(1, std::min<NSUInteger>(12, bh)), x = r(0, bw - cx), y = r(0, bh - cy), tx = r(0, bw - cx), ty = r(0, bh - cy), row = cx * bytes;
            const NSUInteger from0 = r(0, slices - 1), to1 = r(0, slices - 1);
            const MTLSize size = MTLSizeMake(cx * 4 - r(0, 3), cy * 4 - r(0, 3), 1);
            const NSUInteger pitch = r(0, 1) ? row : (row + 63) & ~63ul, first = List{0, 1, bytes, 64}[r(0, 3)];
            id<MTLBuffer> b = [dev newBufferWithLength:first + pitch * cy options:MTLResourceStorageModeShared];
            own(b);
            [keep addObject:b];
            uint8_t *c = (uint8_t *)b.contents;
            for (NSUInteger i = 0; i < b.length; ++i) c[i] = (uint8_t)(1 + rnd() % 255);
            [e copyFromBuffer:b sourceOffset:first sourceBytesPerRow:pitch sourceBytesPerImage:pitch * cy sourceSize:size
                    toTexture:t[0] destinationSlice:from0 destinationLevel:level destinationOrigin:MTLOriginMake(x * 4, y * 4, 0)];
            [e copyFromTexture:t[0] sourceSlice:from0 sourceLevel:level sourceOrigin:MTLOriginMake(x * 4, y * 4, 0) sourceSize:size
                     toTexture:t[1] destinationSlice:to1 destinationLevel:level destinationOrigin:MTLOriginMake(tx * 4, ty * 4, 0)];
            Read d = {nil, List{0, 1, bytes}[r(0, 2)], pitch, row, cy, {}};
            d.b = [dev newBufferWithLength:d.first + pitch * cy options:MTLResourceStorageModeShared];
            own(d.b);
            [e copyFromTexture:t[1] sourceSlice:to1 sourceLevel:level sourceOrigin:MTLOriginMake(tx * 4, ty * 4, 0) sourceSize:size
                      toBuffer:d.b destinationOffset:d.first destinationBytesPerRow:pitch destinationBytesPerImage:pitch * cy];
            for (NSUInteger l = 0; l < cy; ++l) {
                const uint8_t *from = c + first + l * pitch;
                memcpy(&want[0][from0][level][((y + l) * bw + x) * bytes], from, row);
                memcpy(&want[1][to1][level][((ty + l) * bw + tx) * bytes], from, row);
                d.want.insert(d.want.end(), from, from + row);
            }
            reads.push_back(d);
            if (!r(0, 3)) {
                const bool plain = r(0, 1);
                const NSUInteger from = plain ? 0 : r(0, slices - 1), to = r(0, slices - 1);
                if (plain) [e copyFromBuffer:flatBytes sourceOffset:0 sourceBytesPerRow:w / 4 * bytes sourceBytesPerImage:all sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:flat destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [e copyFromTexture:plain ? flat : t[0] sourceSlice:from sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                         toTexture:t[1] destinationSlice:to destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                if (plain) want[1][to][0].assign((const uint8_t *)flatBytes.contents, (const uint8_t *)flatBytes.contents + all);
                else want[1][to][0] = want[0][from][0];
            }
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error && !error) error = cb.error;
    }
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int k = 0; k < 2; ++k) for (NSUInteger s = 0; s < slices; ++s) for (NSUInteger l = 0; l < levels; ++l) {  // every level at the end, as a whole: none has written into another
            const NSUInteger row = (w / 4 >> l) * bytes, rows = h / 4 >> l;
            Read d = {[dev newBufferWithLength:row * rows options:MTLResourceStorageModeShared], 0, row, row, rows, want[k][s][l]};
            own(d.b);
            [e copyFromTexture:t[k] sourceSlice:s sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w >> l, h >> l, 1)
                      toBuffer:d.b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * rows];
            reads.push_back(d);
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error && !error) error = cb.error;
    }
    size_t bad[3] = {};
    for (const Read &d : reads) for (NSUInteger l = 0; l < d.rows; ++l) bad[2] += memcmp((uint8_t *)d.b.contents + d.first + l * d.pitch, &d.want[l * d.row], d.row) != 0;
    for (int k = 0; k < 2; ++k) {
        void *cpu;
        uint64_t size;
        const uint8_t *have = sMemory[nm_v2_host_test_memory(t[k], &cpu, &size)].at;
        for (NSUInteger i = 0; i < w / 4 * (h / 4); ++i) bad[k] += memcmp(have + i * bytes, &want[k][0][0][i * bytes], bytes) != 0;
    }
    std::string paths;
    for (const auto &[k, n] : sPaths) paths += (paths.empty() ? "" : ", ") + k + " x" + std::to_string(n);
    const bool ok = !bad[0] && !bad[1] && !bad[2] && sWrong.empty() && !error && !reads.empty();
    check(name + ", " + std::to_string(reads.size()) + " copies of each kind (" + paths + ")", ok);
    if (!ok) printf("  %zu blocks written wrong, %zu copied wrong, %zu rows read wrong\n  GPU: %s\n  command buffer: %s\n", bad[0], bad[1], bad[2], sWrong.c_str(),
                    error ? error.localizedDescription.UTF8String : "no error");
}

// A whole texture of blocks to another of the same size, however the two were made: seen by the CPU or not, on its own or in a heap. They can have different
// room at their end or between their rows. The commands before and after the copy are looked at too.
static void wholeBlocks(uint32_t seed) {
    struct Kind { MTLStorageMode mode; bool heap; const char *name; };
    static const Kind kKinds[] = {{MTLStorageModeShared, false, "Shared"}, {MTLStorageModePrivate, false, "Private"}, {MTLStorageModeShared, true, "Shared in a heap"},
                                  {MTLStorageModePrivate, true, "Private in a heap"}};
    struct Format { MTLPixelFormat f; NSUInteger bytes, block; const char *name; };
    static const Format kFormats[] = {{MTLPixelFormatBC1_RGBA, 8, 4, "BC1"}, {MTLPixelFormatBC7_RGBAUnorm, 16, 4, "BC7"}, {MTLPixelFormatASTC_4x4_LDR, 16, 4, "ASTC 4x4"},
                                      {MTLPixelFormatASTC_8x8_LDR, 16, 8, "ASTC 8x8"}};
    static const NSUInteger kSizes[][2] = {{16, 16}, {64, 64}, {256, 128}, {300, 77}, {600, 517}, {520, 1030}, {1024, 768}};
    std::mt19937 rnd(seed);
    for (const Kind &a : kKinds) for (const Kind &b : kKinds) @autoreleasepool {
        size_t cases = 0, refused = 0, bad = 0, missing = 0;
        std::string first, gpuSaid;
        for (const Format &f : kFormats) for (const auto &size : kSizes) @autoreleasepool {
            sMemory.clear(); sOwn.clear(); sWrong.clear();
            const NSUInteger w = size[0], h = size[1], row = (w + f.block - 1) / f.block * f.bytes, rows = (h + f.block - 1) / f.block;
            const auto make = [&](const Kind &k) -> id<MTLTexture> {
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:h mipmapped:NO];
                d.storageMode = k.mode;
                d.usage = MTLTextureUsageShaderRead;
                if (!k.heap) return [dev newTextureWithDescriptor:d];
                MTLHeapDescriptor *room = [MTLHeapDescriptor new];
                room.size = [dev heapTextureSizeAndAlignWithDescriptor:d].size * 3;
                room.storageMode = k.mode;
                id<MTLHeap> heap = [dev newHeapWithDescriptor:room];
                [sKeep addObject:heap];
                return [heap newTextureWithDescriptor:d];
            };
            id<MTLTexture> s = make(a), t = make(b);
            if (!s || !t) { ++missing; continue; }
            id<MTLBuffer> in = [dev newBufferWithLength:row * rows options:MTLResourceStorageModeShared], out = [dev newBufferWithLength:row * rows * 2 options:MTLResourceStorageModeShared];
            for (NSUInteger i = 0; i < in.length; ++i) ((uint8_t *)in.contents)[i] = (uint8_t)(1 + rnd() % 255);
            memset(out.contents, 0, out.length);
            for (id<MTLResource> r in @[s, t, in, out]) { [sKeep addObject:r]; own(r); }
            const MTLOrigin zero = MTLOriginMake(0, 0, 0);
            const MTLSize all = MTLSizeMake(w, h, 1);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromBuffer:in sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * rows sourceSize:all toTexture:s destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
            [e copyFromTexture:s sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:all toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
            int part = 0;
            for (id<MTLTexture> x in @[s, t])
                [e copyFromTexture:x sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:all toBuffer:out destinationOffset:row * rows * part++ destinationBytesPerRow:row destinationBytesPerImage:row * rows];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ++cases;
            const bool before = !memcmp(out.contents, in.contents, row * rows), copied = !memcmp((uint8_t *)out.contents + row * rows, in.contents, row * rows);
            refused += cb.status != MTLCommandBufferStatusCompleted;
            bad += !before || !copied;
            if (gpuSaid.empty()) gpuSaid = sWrong;
            if (first.empty() && (cb.status != MTLCommandBufferStatusCompleted || !before || !copied))
                first = std::string(f.name) + " " + std::to_string(w) + "x" + std::to_string(h) + ": the commands around it " + (before ? "ran" : "did NOT run") + ", the copy " + (copied ? "arrived" : "did not arrive") +
                        ", the command buffer says " + (cb.error ? cb.error.localizedDescription.UTF8String : "nothing");
        }
        check(std::string("whole blocks, ") + a.name + " to " + b.name + ": " + std::to_string(cases) + " copies, " + std::to_string(refused) + " refused, " + std::to_string(bad) + " wrong, " +
              std::to_string(missing) + " not made", cases && !missing && !refused && !bad && gpuSaid.empty());
        if (!first.empty() || !gpuSaid.empty()) printf("  the first: %s\n  GPU: %s\n", first.c_str(), gpuSaid.c_str());
    }
}

static void refused(void) {
    sMemory.clear(); sOwn.clear(); sWrong.clear();
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    [sKeep addObject:t];
    id<MTLBuffer> a = [dev newBufferWithLength:4 options:0], b = [dev newBufferWithLength:4 options:0], c = [dev newBufferWithLength:12 options:0];
    own(t); own(a); own(b); own(c);
    memcpy(a.contents, "left", 4);
    memcpy(b.contents, "last", 4);
    const auto put = [&](id<MTLBlitCommandEncoder> e, id<MTLBuffer> from, NSUInteger x) {
        [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:4 sourceBytesPerImage:4 sourceSize:MTLSizeMake(1, 1, 1)
                toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(x, 0, 0)];
    };
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    put(e, a, 0);
    put(e, a, 64);                                                                             // outside
    put(e, b, 2);
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(3, 1, 1)
              toBuffer:c destinationOffset:0 destinationBytesPerRow:12 destinationBytesPerImage:12];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check("a refused copy: the others run", !memcmp(c.contents, "left\0\0\0\0last", 12) && sWrong.empty());
    check("a refused copy: the command buffer says so", cb.status == MTLCommandBufferStatusError && cb.error != nil);
    cb = [queue commandBuffer];
    e = [cb blitCommandEncoder];
    put(e, b, 0);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check("the next command buffer is fine", cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
}

int main(int argc, char **argv) {
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    const int rounds = argc > 1 ? atoi(argv[1]) : 3;
    const uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 1;
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        sKeep = [NSMutableArray array];
        nm_v2_host_test_set_gpu(gpu);
        refused();
        wholeBlocks(seed);
        for (int i = 0; i < rounds; ++i) for (int k = 0; k < 4; ++k) @autoreleasepool {
            round_(seed + (uint32_t)i, k & 1, k & 2 ? MTLStorageModeShared : MTLStorageModePrivate,
                   std::string(k & 1 ? "letters" : "icons") + (k & 2 ? ", Shared" : ", Private") + ", round " + std::to_string(i));
        }
    }
    @autoreleasepool {
        for (int i = 0; i < rounds; ++i) for (MTLStorageMode mode : {MTLStorageModeShared, MTLStorageModePrivate}) {
            const std::string end = std::string(mode == MTLStorageModeShared ? ", Shared" : ", Private") + ", round " + std::to_string(i);
            for (NSUInteger levels : {4, 1}) for (NSUInteger slices : {1, 3}) {
                const std::string what = std::string(levels > 1 ? "" : ", one level") + (slices > 1 ? ", 3 slices" : "");
                blocks(seed + (uint32_t)i, MTLPixelFormatBC1_RGBA, 8, mode, levels, slices, "BC1" + what + end);
                blocks(seed + (uint32_t)i, MTLPixelFormatBC7_RGBAUnorm, 16, mode, levels, slices, "BC7" + what + end);
                blocks(seed + (uint32_t)i, MTLPixelFormatASTC_4x4_LDR, 16, mode, levels, slices, "ASTC" + what + end);
            }
        }
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}

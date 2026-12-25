// SPDX-License-Identifier: BSD-2-Clause-Patent
// Smaller levels of textures in rows, on the A810. A descriptor names the address and the pitch of its first level; where the others lie the GPU works out by
// itself. This test does it too, from the words of the descriptor alone, and halves the pitch in both ways a GPU can: in bytes, and as the A810 does, in whole
// texels, rounded up for blocks. That this is its way is checked against what level_rows of nm-gpubench found on the phone. What the test
// finds there has to be what was written into the level. Every level is also the first one of a view, because then the GPU starts from that one's pitch.
// Built for the A810 and run by tools/run_objc_tests.py without NATIVE_METAL_LEVEL_ROWS, with 1, and with 0, where the A810's way has to go wrong.
// Argument: SEED.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "native_metal/command_batch.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" uint16_t nm_v2_host_test_texture_layout(id<MTLTexture> tex);
extern "C" uint64_t nm_v2_host_test_memory(id<MTLResource> r, void **cpu, uint64_t *bytes);
extern "C" BOOL nm_v2_host_test_texture_pack_a740_desc(id<MTLTexture> tex, uint32_t outDwords[16]);

@protocol OneLevel
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)d;
@end

static int sFailed;
static id<MTLDevice> dev;
static bool on;   // the switch
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

struct Format { MTLPixelFormat f; const char *name; uint32_t bytes, block; };
static const Format kFormats[] = {
    {MTLPixelFormatR8Unorm, "R8", 1, 1}, {MTLPixelFormatRG8Unorm, "RG8", 2, 1}, {MTLPixelFormatRGBA8Unorm, "RGBA8", 4, 1}, {MTLPixelFormatBGRA8Unorm_sRGB, "BGRA8 sRGB", 4, 1},
    {MTLPixelFormatRGB10A2Unorm, "RGB10A2", 4, 1}, {MTLPixelFormatRGBA16Float, "RGBA16F", 8, 1}, {MTLPixelFormatRGBA32Float, "RGBA32F", 16, 1},
    {MTLPixelFormatBC1_RGBA, "BC1", 8, 4}, {MTLPixelFormatASTC_4x4_LDR, "ASTC", 16, 4}};
enum Halves { kBytes, kTexels };

static uint32_t up(uint32_t v) { return (std::max(v, 1u) + 63) & ~63u; }
struct Level { uint64_t va; uint32_t pitch, w, rows; };
static std::vector<Level> levels(id<MTLTexture> t, const Format &f, Halves way) {
    uint32_t d[16] = {};
    if (!nm_v2_host_test_texture_pack_a740_desc(t, d)) return {};
    uint64_t va = d[0] | (uint64_t)(d[1] & 0x1ffff) << 32;
    const uint32_t w = d[2] & 0x7fff, h = d[2] >> 15 & 0x7fff, pitch = d[6] >> 3 & 0x1fffff;
    std::vector<Level> all;
    for (uint32_t l = 0; l < t.mipmapLevelCount; ++l) {
        const uint32_t p = l == 0 ? pitch : way == kTexels ? up(((pitch / f.bytes + (f.block > 1 ? (1u << l) - 1 : 0)) >> l) * f.bytes) : up(pitch >> l);
        const uint32_t lw = std::max(w >> l, 1u), rows = (std::max(h >> l, 1u) + f.block - 1) / f.block;
        all.push_back({va, p, (lw + f.block - 1) / f.block * f.bytes, rows});
        va += (uint64_t)p * rows;
    }
    return all;
}

struct Count { long levels = 0, wrong[2] = {0, 0}, views = 0, lost = 0, longer = 0; };   // views: from a later level on, and bytes are halved
static void filled(const Format &f, uint32_t w, uint32_t h, uint32_t slices, id<MTLHeap> heap, std::mt19937 &rnd, Count &n) {   // the CPU writes and looks
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:h mipmapped:YES];
    if (slices > 1) { d.textureType = MTLTextureType2DArray; d.arrayLength = slices; }
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> t = heap ? [heap newTextureWithDescriptor:d] : [dev newTextureWithDescriptor:d];
    if (!t || nm_v2_host_test_texture_layout(t) != NM_LAYOUT_LINEAR) { ++n.lost; return; }
    void *cpu = nullptr;
    uint64_t bytes = 0;
    const uint64_t va = nm_v2_host_test_memory(t, &cpu, &bytes);
    const uint32_t count = (uint32_t)t.mipmapLevelCount;
    std::vector<std::vector<uint8_t>> want;
    for (uint32_t s = 0; s < slices; ++s) for (uint32_t l = 0; l < count; ++l) {
        const uint32_t lw = std::max(w >> l, 1u), lh = std::max(h >> l, 1u), row = (lw + f.block - 1) / f.block * f.bytes, rows = (lh + f.block - 1) / f.block;
        std::vector<uint8_t> v((size_t)row * rows);
        for (uint8_t &b : v) b = (uint8_t)(rnd() >> 7);
        [t replaceRegion:MTLRegionMake2D(0, 0, lw, lh) mipmapLevel:l slice:s withBytes:v.data() bytesPerRow:row bytesPerImage:0];
        std::vector<uint8_t> back(v.size());
        [t getBytes:back.data() bytesPerRow:row bytesPerImage:0 fromRegion:MTLRegionMake2D(0, 0, lw, lh) mipmapLevel:l slice:s];
        n.lost += back != v;
        want.push_back(std::move(v));
    }
    for (uint32_t s = 0; s < slices; ++s) for (uint32_t first = 0; first < count; ++first) {
        id<MTLTexture> view = [t newTextureViewWithPixelFormat:f.f textureType:MTLTextureType2D levels:NSMakeRange(first, count - first) slices:NSMakeRange(s, 1)];
        if (!view) { ++n.lost; continue; }
        for (Halves way : {kBytes, kTexels}) {
            const std::vector<Level> all = levels(view, f, way);
            if (all.size() != count - first) { ++n.lost; continue; }
            for (uint32_t l = 0; l < all.size(); ++l) {
                const Level &a = all[l];
                const std::vector<uint8_t> &v = want[s * count + first + l];
                bool same = v.size() == (size_t)a.w * a.rows;
                for (uint32_t y = 0; same && y < a.rows; ++y) {
                    const uint64_t at = a.va - va + (uint64_t)y * a.pitch;
                    same = at + a.w <= bytes && !memcmp((const uint8_t *)cpu + at, &v[(size_t)y * a.w], a.w);
                }
                if (first == 0) n.wrong[way] += !same;
                else if (way == kBytes) n.views += !same;
                else n.wrong[way] += !same && on;
                n.levels += way == kBytes;
            }
        }
    }
    const std::vector<Level> whole = levels(t, f, kBytes);
    n.longer += !whole.empty() && whole[0].pitch != up(whole[0].w);
}
static void placed(const Format &f, uint32_t w, uint32_t h, Count &n) {   // nobody but the GPU sees it: a level on its own is where the driver writes to
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:h mipmapped:YES];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    if (!t || nm_v2_host_test_texture_layout(t) != NM_LAYOUT_LINEAR) { ++n.lost; return; }
    for (Halves way : {kBytes, kTexels}) {
        const std::vector<Level> all = levels(t, f, way);
        if (all.size() != t.mipmapLevelCount) { ++n.lost; continue; }
        for (uint32_t l = 0; l < all.size(); ++l) {
            id<MTLTexture> one = [t newTextureViewWithPixelFormat:f.f textureType:MTLTextureType2D levels:NSMakeRange(l, 1) slices:NSMakeRange(0, 1)];
            const std::vector<Level> its = levels(one, f, way);
            n.wrong[way] += its.size() != 1 || its[0].va != all[l].va || (its[0].pitch != all[l].pitch && all[l].rows > 1);
            n.levels += way == kBytes;
        }
    }
}

// 8 formats in 9 sizes, all levels, as the phone read them with the shortest rows: wrong pixels, the first wrong level and its first wrong row. All others were right.
static void measured() {
    static const Format formats[] = {
        {MTLPixelFormatR8Unorm, "R8", 1, 1}, {MTLPixelFormatRG8Unorm, "RG8", 2, 1}, {MTLPixelFormatRGBA8Unorm, "RGBA8", 4, 1}, {MTLPixelFormatRGBA16Float, "RGBA16F", 8, 1},
        {MTLPixelFormatRGBA32Uint, "RGBA32", 16, 1}, {MTLPixelFormatBC1_RGBA, "BC1", 8, 4}, {MTLPixelFormatBC7_RGBAUnorm, "BC7", 16, 4}, {MTLPixelFormatASTC_8x8_LDR, "ASTC 8x8", 16, 8}};
    static const uint32_t sizes[][2] = {{520, 1030}, {260, 1030}, {1030, 260}, {300, 2000}, {2000, 300}, {1000, 257}, {600, 517}, {1025, 1025}, {8256, 260}};
    static const struct { const char *format; uint32_t w, pixels, level, row; } phone[] = {
        {"RG8", 8256, 127, 7, 1}, {"RGBA8", 520, 667, 5, 1}, {"RGBA8", 1030, 311, 5, 1}, {"RGBA8", 1025, 1333, 5, 1}, {"RGBA8", 8256, 127, 7, 1},
        {"RGBA16F", 520, 2699, 4, 1}, {"RGBA16F", 260, 1351, 4, 1}, {"RGBA16F", 1030, 1303, 4, 1}, {"RGBA16F", 1025, 5397, 4, 1}, {"RGBA16F", 8256, 127, 7, 1},
        {"RGBA32", 520, 2699, 4, 1}, {"RGBA32", 260, 5431, 3, 1}, {"RGBA32", 1030, 1303, 4, 1}, {"RGBA32", 300, 161, 6, 1}, {"RGBA32", 600, 17, 7, 1}, {"RGBA32", 1025, 21717, 3, 1},
        {"RGBA32", 8256, 127, 7, 1}, {"BC1", 8256, 31, 9, 0}, {"BC7", 8256, 15, 10, 0}, {"ASTC 8x8", 8256, 31, 9, 0}};
    int seen = 0, told = 0;
    for (const Format &f : formats) for (const auto &size : sizes) @autoreleasepool {
        const uint32_t w = size[0], h = size[1];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:h mipmapped:YES];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        const std::vector<Level> all = levels(t, f, kTexels);
        uint32_t want[3] = {0, 0, 0}, got[3] = {0, 0, 0};
        for (const auto &p : phone) if (!on && p.w == w && !strcmp(p.format, f.name)) { want[0] = p.pixels; want[1] = p.level; want[2] = p.row; }
        for (uint32_t l = 0; l < all.size(); ++l) {
            const std::vector<Level> its = levels([t newTextureViewWithPixelFormat:f.f textureType:MTLTextureType2D levels:NSMakeRange(l, 1) slices:NSMakeRange(0, 1)], f, kTexels);
            for (uint32_t y = 0; its.size() == 1 && y < all[l].rows; ++y) {
                if (its[0].va + (uint64_t)y * its[0].pitch == all[l].va + (uint64_t)y * all[l].pitch) continue;
                if (!got[0]) { got[1] = l; got[2] = y * f.block; }
                got[0] += std::max(w >> l, 1u) * std::min(f.block, std::max(h >> l, 1u) - y * f.block);
            }
        }
        const bool same = !all.empty() && !memcmp(want, got, sizeof got);
        if (!same) printf("    %s %ux%u: %u wrong, level %u row %u; expected %u, level %u row %u\n", f.name, w, h, got[0], got[1], got[2], want[0], want[1], want[2]);
        seen += same; told += want[0] != 0;
    }
    check(std::string(on ? "no level is wrong in the 72 textures of the phone's test: " : "72 textures are wrong exactly where the phone found them so: ") + std::to_string(seen) + ", with something wrong " + std::to_string(told),
          seen == 72 && told == (on ? 0 : 20));
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const uint32_t seed = argc > 1 ? (uint32_t)atoi(argv[1]) : 1;
        const char *e = getenv("NATIVE_METAL_LEVEL_ROWS");
        on = !(e && !strcmp(e, "0"));
        std::mt19937 rnd(seed);
        dev = nm_v2_create_host_test_device();
        std::vector<uint32_t> widths = {1, 3, 16, 17, 33, 64, 128, 255, 256, 260, 300, 390, 512, 520, 600, 750, 768, 1000, 1024, 1025, 1030, 1080, 1125, 1170, 2000, 2064, 2592, 4097, 8193, 8256, 16384};
        for (int i = 0; i < 30; ++i) widths.push_back(1 + rnd() % (i % 2 ? 4096 : 16384));
        for (const Format &f : kFormats) @autoreleasepool {
            Count n, h, p;
            for (uint32_t w : widths) @autoreleasepool {
                filled(f, w, 8 + rnd() % 30, 1, nil, rnd, n);
                if (w <= 2048) filled(f, w, 1 + rnd() % 300, 3, nil, rnd, n);
                placed(f, w, 1 + rnd() % 2000, p);
                if (w > 4096) continue;
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:20 mipmapped:YES];
                d.storageMode = MTLStorageModeShared;
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
                MTLHeapDescriptor *room = [MTLHeapDescriptor new];
                room.size = [dev heapTextureSizeAndAlignWithDescriptor:d].size;   // not a byte more than was asked for
                room.storageMode = MTLStorageModeShared;
                filled(f, w, 20, 1, [dev newHeapWithDescriptor:room], rnd, h);
            }
            const std::string told[] = {std::string(f.name) + ", of its own", std::string(f.name) + ", in a heap", std::string(f.name) + ", only the GPU sees it"};
            const Count *all[] = {&n, &h, &p};
            for (int k = 0; k < 3; ++k) {
                const Count &c = *all[k];
                const std::string sum = ": " + std::to_string(c.levels) + " levels, wrong " + std::to_string(c.wrong[kBytes]) + " if bytes are halved, " + std::to_string(c.wrong[kTexels]) +
                                        " as the A810 does it, " + std::to_string(c.views) + " in later views, not made or not kept " + std::to_string(c.lost);
                check(told[k] + sum, c.levels > 0 && !c.lost && !c.wrong[kBytes] && (on ? !c.views : k || c.views > 0) && (on ? c.wrong[kTexels] == 0 : f.bytes < (f.block > 1 ? k == 1 ? 16u : 8u : 4u) || c.wrong[kTexels] > 0));
            }
            check(std::string(f.name) + ": textures with longer rows than they need: " + std::to_string(n.longer), (n.longer > 0) == on);
        }
        measured();
        for (uint32_t w : {520u, 1025u, 1170u}) {   // without smaller levels nothing may change
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:40 mipmapped:NO];
            d.storageMode = MTLStorageModeShared;
            const std::vector<Level> l = levels([dev newTextureWithDescriptor:d], kFormats[5], kBytes);
            const NSUInteger before = [(id<OneLevel>)dev requiredLinearTextureBytesPerRowForDescriptor:d];
            check("one level, " + std::to_string(w) + " wide: rows of " + std::to_string(l.empty() ? 0 : l[0].pitch) + " bytes, as before", l.size() == 1 && l[0].pitch == before);
        }
    }
    printf(sFailed ? "LEVEL ROWS TEST FAILED: %d\n" : "LEVEL ROWS TEST PASSED\n", sFailed);
    return sFailed != 0;
}

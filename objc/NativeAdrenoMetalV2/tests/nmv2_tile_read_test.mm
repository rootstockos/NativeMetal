// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_TILES_READ: textures that are only read lie in tiles. The GPU is the one of nmv2_xr10_test.mm, which runs the command stream on the memory of the
// driver and follows the caches; here it also knows tiles. Its tiles are not the A810's, whose order nm-gpubench tile_read looks at: they are made so that a
// pixel is found again only by who names the same address, pitch, size of a pixel and kind of format, and the channels in the order tiles have.
// Random copies go into such textures, between them and out of them, whole and in parts, from any byte on and of what the GPU has just written; all three
// kinds of shaders read them, also through views. Every pixel has to be what a plain copy gives. Then the list of what is in tiles and what stays in rows.
// Arguments: ROUNDS SEED. The variable can be 0, 1 (as without it) or 2.
#define NMV2_VIDEO_TEST 1
#include "nmv2_xr10_test.mm"

static int sMode = 1;
static std::map<std::string, int> sWays;
static uint32_t pixelBytes(uint32_t f) { return f >= 0x82 && f <= 0x84 ? 16 : (f >= 0x60 && f <= 0x69) ? 8 : (f >= 0x02 && f <= 0x06) ? 1 : f >= 0x0f && f <= 0x19 ? 2 : 4; }
static bool eights(uint32_t f) { return f >= 0x30 && f <= 0x34; }
struct Lay { uint64_t va; uint32_t pitch, format, swap; bool tiles; };
static uint64_t place(const Lay &l, uint32_t x, uint32_t y) {
    const uint32_t bpp = pixelBytes(l.format);
    if (!l.tiles) return l.va + (uint64_t)y * l.pitch + (uint64_t)x * bpp;
    const bool pair = l.format >= 0x0f && l.format <= 0x12, flat = bpp == 1 || pair;   // two channels of 8 bits lie differently from one of 16
    const uint32_t wide = flat ? 128 : bpp == 2 ? 256 : 64 * bpp, high = flat ? 32 : 16, w = wide / bpp, n = w * high;
    if (l.pitch % wide || l.swap || l.va % 4096) wrong("tiles with pitch " + std::to_string(l.pitch) + ", channel order " + std::to_string(l.swap) + ", address " + std::to_string(l.va % 4096));
    const uint32_t k = (y % high * w + x % w) * (pair ? 5 : 3) % n;
    return l.va + (uint64_t)(y / high) * l.pitch * high + (uint64_t)(x / w) * wide * high + (uint64_t)k * bpp;
}
struct Line {   // asks for the memory and the caches once for the pixels of one line in a row
    uint64_t n = 0;
    uint8_t *p = nullptr;
    uint8_t *at(uint64_t va, uint32_t bytes, bool write, int who) {
        if ((va + bytes - 1) >> 6 != va >> 6) { touch(va, bytes, write, who); n = 0; return ::at(va, bytes); }
        if (va >> 6 == n) return p + (va & 63);
        touch(va, bytes, write, who);
        if (uint8_t *whole = va >= 64 ? find(sGpuOnly, va & ~63ull, 64) : nullptr) { n = va >> 6; p = whole; return p + (va & 63); }
        if (uint8_t *whole = find(sGpuOnly, va, bytes) ? nullptr : find(sSpace->memory, va & ~63ull, 64)) { n = va >> 6; p = whole; return p + (va & 63); }
        n = 0;
        return ::at(va, bytes);
    }
};
static std::vector<uint8_t> look(const Lay &l, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, int who) {   // pixels with their channels in the order r g b a
    const uint32_t bpp = pixelBytes(l.format);
    std::vector<uint8_t> all((size_t)w * h * bpp);
    Line line;
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
        uint8_t *to = &all[((size_t)y * w + x) * bpp];
        memcpy(to, line.at(place(l, x0 + x, y0 + y), bpp, false, who), bpp);
        if (l.swap && eights(l.format)) std::swap(to[0], to[2]);
        else if (l.swap) wrong("a channel order this test does not know");
    }
    return all;
}
// The next smaller level. Which filter is all the same here, but it is one: every byte the mean of four.
static std::vector<uint8_t> smaller(const std::vector<uint8_t> &v, uint32_t w, uint32_t h, uint32_t bpp) {
    const uint32_t dw = std::max(w / 2, 1u), dh = std::max(h / 2, 1u);
    std::vector<uint8_t> o((size_t)dw * dh * bpp);
    for (uint32_t y = 0; y < dh; ++y) for (uint32_t x = 0; x < dw; ++x) for (uint32_t b = 0; b < bpp; ++b) {
        uint32_t sum = 2;
        for (uint32_t k = 0; k < 4; ++k) sum += v[((size_t)std::min(2 * y + (k >> 1), h - 1) * w + std::min(2 * x + (k & 1), w - 1)) * bpp + b];
        o[((size_t)y * dw + x) * bpp + b] = (uint8_t)(sum / 4);
    }
    return o;
}
static bool copied(std::map<uint32_t, uint32_t> &r) {
    if (r[0x8c00] >> 7 & 1) return false;
    const uint32_t from = r[0xb2c0], to = r[0x8c17];
    const Lay s = {r[0xb2c2] | (uint64_t)r[0xb2c3] << 32, r[0xb2c4] >> 3, from & 0xff, from >> 10 & 3, (from >> 8 & 3) == 3};
    const Lay d = {r[0x8c18] | (uint64_t)r[0x8c19] << 32, (r[0x8c1a] & 0xffff) << 6, to & 0xff, to >> 10 & 3, (to >> 8 & 3) == 3};
    if ((from | to) >> 12 & 1) { wrong("a compressed picture"); return true; }
    const uint32_t bpp = pixelBytes(s.format), x0 = r[0x8505] & 0x3fff, y0 = r[0x8505] >> 16 & 0x3fff, x1 = r[0x8506] & 0x3fff, y1 = r[0x8506] >> 16 & 0x3fff, w = x1 - x0 + 1, h = y1 - y0 + 1;
    const bool buffer = r[0xb2d2] >> 29 == 5;
    if (bpp != pixelBytes(d.format)) { wrong("a copy between sizes of pixels"); return true; }
    if (buffer ? s.va % bpp || s.pitch % bpp || s.tiles : (s.va & 63) || (s.pitch & 63)) wrong("a source gen8 cannot read");
    if ((r[0xb2d2] >> 16 & 0x3f) || (d.va & 63)) wrong("a target gen8 cannot write");
    if ((from ^ to) >> 13 & 1) wrong("one side of a copy is sRGB");
    ++sWays[std::string(s.tiles ? "tiles" : buffer ? "buffer" : "rows") + " to " + (d.tiles ? "tiles" : "rows")];
    std::vector<uint8_t> all;
    if (from >> 16 & 1) {   // with a filter: the whole of a level into the next
        const uint32_t sw = r[0xb2c1] & 0x7fff, sh = r[0xb2c1] >> 15 & 0x7fff;
        if (x0 || y0 || w != std::max(sw / 2, 1u) || h != std::max(sh / 2, 1u) || r[0x8501] || r[0x8503]) wrong("a level that is not half of the one before");
        all = smaller(look(s, 0, 0, sw, sh, kShader), sw, sh, bpp);
        ++sWays["smaller levels"];
    } else all = look(s, (uint32_t)((int32_t)r[0x8501] >> 8), (uint32_t)((int32_t)r[0x8503] >> 8), w, h, kShader);
    Line line;
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
        uint8_t *p = &all[((size_t)y * w + x) * bpp];
        if (d.swap && eights(d.format)) std::swap(p[0], p[2]);
        memcpy(line.at(place(d, x0 + x, y0 + y), bpp, true, kPass), p, bpp);
    }
    return true;
}
struct Saw { uint32_t w, h, format; bool tiles, srgb; std::vector<uint8_t> pixels; };
static std::vector<Saw> sSaw;
static bool sPixels = true;   // false: only what the descriptor says
static void sees(uint64_t set) {   // a shader with a texture in slot 0
    const Image i = image(set + 64 * 32);
    const uint32_t *d = (const uint32_t *)at(set + 64 * 32, 64);
    const Lay l = {i.va, i.pitch, i.format, d[3] >> 8 & 3, (d[4] & 3) == 3};
    Saw s = {i.w, i.h, i.format, l.tiles, (d[4] >> 5 & 1) != 0, {}};
    if (sPixels) {
        const uint32_t b = i.format >= 0xb3 && i.format <= 0xce ? 4 : 1;   // blocks: the copies see them as pixels of 8 or 16 bytes
        Lay as = l;
        if (b == 4) as.format = i.format == 0xb3 ? 0x67 : 0x82;   // BC1 has 8 bytes
        s.pixels = look(as, 0, 0, (i.w + b - 1) / b, (i.h + b - 1) / b, kShader);
    }
    sSaw.push_back(s);
}
static bool ran(uint64_t, uint64_t set, uint32_t, uint32_t, const uint32_t *) { sees(set); return true; }
static bool drew(std::map<uint32_t, uint32_t> &r, uint32_t) {
    for (uint32_t s : {0xab0au, 0xab0cu}) sees((r[s] | (uint64_t)r[s + 1] << 32) & 0x1ffffffffffc0ull);   // the vertex shader's, the fragment shader's
    return true;
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableArray *sKeepAll;
static std::vector<std::vector<uint8_t>> sBehind;
static id<MTLComputePipelineState> kernel;
static id<MTLRenderPipelineState> drawing;
static id<MTLTexture> canvas;
static void known(id<MTLResource> r) {
    void *cpu = nullptr;
    uint64_t bytes = 0;
    const uint64_t va = nm_v2_host_test_memory(r, &cpu, &bytes);
    if (!cpu) { sBehind.emplace_back(bytes, 0x5a); cpu = sBehind.back().data(); }
    note(va, cpu, bytes);
    [sKeepAll addObject:r];
}
static void shaders(id<MTLCommandBuffer> cb, id<MTLTexture> t, bool draw) {
    if (!draw) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:kernel];
        [e setTexture:t atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
        return;
    }
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = canvas;
    p.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:drawing];
    [e setVertexTexture:t atIndex:0];
    [e setFragmentTexture:t atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
}
static NSError *finish(id<MTLCommandBuffer> cb) { [cb commit]; [cb waitUntilCompleted]; return cb.error; }

struct Format { MTLPixelFormat f, view; const char *name; uint32_t bytes, block; int from; bool turned; };   // from: the switch that puts it in tiles
static const Format kFormats[] = {
    {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, "RGBA8", 4, 1, 1, false}, {MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA8Unorm, "RGBA8 sRGB", 4, 1, 1, false},
    {MTLPixelFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm_sRGB, "BGRA8", 4, 1, 1, true}, {MTLPixelFormatBGRA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm, "BGRA8 sRGB", 4, 1, 1, true},
    {MTLPixelFormatR8Unorm, MTLPixelFormatR8Unorm, "R8", 1, 1, 1, false}, {MTLPixelFormatRG8Unorm, MTLPixelFormatRG8Unorm, "RG8", 2, 1, 1, false},
    {MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA16Float, "RGBA16F", 8, 1, 1, false}, {MTLPixelFormatR16Unorm, MTLPixelFormatR16Unorm, "R16", 2, 1, 2, false},
    {MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB, "BC1", 8, 4, 2, false}, {MTLPixelFormatBC7_RGBAUnorm, MTLPixelFormatBC7_RGBAUnorm_sRGB, "BC7", 16, 4, 2, false},
    {MTLPixelFormatASTC_4x4_LDR, MTLPixelFormatASTC_4x4_sRGB, "ASTC", 16, 4, 2, false}};

struct Pic {
    id<MTLTexture> t;
    Format f;
    NSUInteger w, h, levels, slices;
    bool tiles;
    std::vector<std::vector<uint8_t>> want;   // [slice * levels + level], tight rows of blocks
    std::vector<bool> known;                  // a level that was written as a whole; before that nobody may look
    NSUInteger bw(NSUInteger l) const { return (std::max<NSUInteger>(w >> l, 1) + f.block - 1) / f.block; }
    NSUInteger bh(NSUInteger l) const { return (std::max<NSUInteger>(h >> l, 1) + f.block - 1) / f.block; }
    std::vector<uint8_t> &at(NSUInteger s, NSUInteger l) { return want[s * levels + l]; }
};
static Pic picture(const Format &f, NSUInteger w, NSUInteger h, NSUInteger levels, NSUInteger slices, MTLStorageMode mode) {
    Pic p = {nil, f, w, h, levels, slices, false, {}, {}};
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:w height:h mipmapped:NO];
    d.mipmapLevelCount = levels;
    if (slices > 1) { d.textureType = MTLTextureType2DArray; d.arrayLength = slices; }
    d.storageMode = mode;
    d.usage = MTLTextureUsageShaderRead;
    p.t = [dev newTextureWithDescriptor:d];
    known(p.t);
    p.tiles = mode == MTLStorageModePrivate && w >= 256 && h >= 256 && w <= 8192 && h <= 8192 && p.bw(0) * p.bh(0) * f.bytes > 65536 && sMode >= (slices > 1 || p.bw(0) * f.bytes % 64 ? 2 : f.from);
    for (NSUInteger s = 0; s < slices; ++s) for (NSUInteger l = 0; l < levels; ++l) p.want.emplace_back(p.bw(l) * p.bh(l) * f.bytes), p.known.push_back(false);
    return p;
}
static std::vector<uint8_t> logical(const std::vector<uint8_t> &v, bool turned) {
    std::vector<uint8_t> o = v;
    if (turned) for (size_t i = 0; i < o.size(); i += 4) std::swap(o[i], o[i + 2]);
    return o;
}

static void copies(uint32_t seed, const Format &f, NSUInteger w, NSUInteger h, NSUInteger levels, NSUInteger slices, const std::string &name) {
    std::mt19937 rnd(seed * 977 + (uint32_t)f.f);
    const auto r = [&](NSUInteger a, NSUInteger b) { return a + rnd() % (b - a + 1); };
    sKeepAll = [NSMutableArray array];
    sBehind.clear(); sWays.clear(); sSaw.clear();
    known(canvas);
    Pic p[3] = {picture(f, w, h, levels, slices, MTLStorageModePrivate), picture(f, w, h, levels, slices, MTLStorageModePrivate), picture(f, w, h, levels, slices, MTLStorageModeShared)};
    struct Read { id<MTLBuffer> b; NSUInteger first, pitch, row, rows; std::vector<uint8_t> want; };
    struct Look { std::vector<uint8_t> want; bool tiles, srgb; };
    NSError *error = nil;
    size_t reads = 0, badReads = 0, looks = 0, badLooks = 0, badLay = 0;
    using Pair = NSUInteger[];
    for (int round = 0; round < 6; ++round) @autoreleasepool {
        std::vector<Read> back;
        std::vector<Look> shown;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (NSUInteger n = r(3, 7); n; --n) {
            Pic &a = p[r(0, 2)];
            const NSUInteger s = r(0, slices - 1), l = r(0, 2) ? 0 : r(0, levels - 1), bw = a.bw(l), bh = a.bh(l), lw = std::max<NSUInteger>(w >> l, 1), lh = std::max<NSUInteger>(h >> l, 1);
            const bool all = !a.known[s * levels + l] || r(0, 3) == 0;
            const NSUInteger cx = all ? bw : r(1, bw), cy = all ? bh : r(1, bh), x = all ? 0 : r(0, bw - cx), y = all ? 0 : r(0, bh - cy), row = cx * f.bytes;
            const MTLOrigin from = MTLOriginMake(x * f.block, y * f.block, 0);
            const MTLSize size = MTLSizeMake(std::min(cx * f.block, lw - from.x), std::min(cy * f.block, lh - from.y), 1);
            const auto put = [&](Pic &to, NSUInteger ts, NSUInteger tx, NSUInteger ty, const uint8_t *src, NSUInteger pitch) {
                for (NSUInteger k = 0; k < cy; ++k) memcpy(&to.at(ts, l)[((ty + k) * bw + tx) * f.bytes], src + k * pitch, row);
                if (cx == bw && cy == bh) to.known[ts * levels + l] = true;
            };
            const NSUInteger what = r(0, 9);
            if (levels > 1 && f.block == 1 && what > 6) {   // the smaller levels from the largest, as MTKTextureLoader does
                bool full = true;
                for (NSUInteger i = 0; i < slices; ++i) full &= a.known[i * levels];
                if (full) {
                    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                    [e generateMipmapsForTexture:a.t];
                    [e endEncoding];
                    for (NSUInteger i = 0; i < slices; ++i) for (NSUInteger k = 1; k < levels; ++k)
                        a.at(i, k) = smaller(a.at(i, k - 1), (uint32_t)a.bw(k - 1), (uint32_t)a.bh(k - 1), f.bytes), a.known[i * levels + k] = true;
                }
            }
            if (all || what < 3) {   // from a buffer, which the CPU or the GPU has written
                const NSUInteger pitch = r(0, 1) ? row : (row + 63) & ~63ul, first = Pair{0, f.bytes, 64, 1}[r(0, 3)];
                id<MTLBuffer> b = [dev newBufferWithLength:first + pitch * cy options:MTLResourceStorageModeShared];
                known(b);
                uint8_t *c = (uint8_t *)b.contents;
                for (NSUInteger i = 0; i < b.length; i += 4) { const uint32_t v = rnd(); memcpy(c + i, &v, std::min<NSUInteger>(4, b.length - i)); }
                id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                if (r(0, 3) == 0 && first % 4 == 0 && b.length % 4 == 0) {
                    id<MTLBuffer> g = [dev newBufferWithLength:b.length options:r(0, 1) ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
                    known(g);
                    [e copyFromBuffer:b sourceOffset:0 toBuffer:g destinationOffset:0 size:b.length];
                    b = g;
                }
                [e copyFromBuffer:b sourceOffset:first sourceBytesPerRow:pitch sourceBytesPerImage:pitch * cy sourceSize:size
                        toTexture:a.t destinationSlice:s destinationLevel:l destinationOrigin:from];
                [e endEncoding];
                put(a, s, x, y, c + first, pitch);
            } else if (what < 6) {   // to another one, or to another place of a third
                Pic &o = p[r(0, 2)];
                if (&o == &a) continue;
                const NSUInteger ts = r(0, slices - 1);
                const bool whole = r(0, 2) == 0;
                if (!whole && !o.known[ts * levels + l]) continue;
                id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                if (whole) {
                    [e copyFromTexture:a.t sourceSlice:s sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(lw, lh, 1)
                             toTexture:o.t destinationSlice:ts destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
                    o.at(ts, l) = a.at(s, l);
                    o.known[ts * levels + l] = true;
                } else {
                    const bool cut = size.width % f.block || size.height % f.block;
                    const NSUInteger tx = cut ? x : r(0, bw - cx), ty = cut ? y : r(0, bh - cy);
                    if (!cut && (tx + cx) * f.block > lw) { [e endEncoding]; continue; }
                    if (!cut && (ty + cy) * f.block > lh) { [e endEncoding]; continue; }
                    [e copyFromTexture:a.t sourceSlice:s sourceLevel:l sourceOrigin:from sourceSize:size
                             toTexture:o.t destinationSlice:ts destinationLevel:l destinationOrigin:MTLOriginMake(tx * f.block, ty * f.block, 0)];
                    put(o, ts, tx, ty, &a.at(s, l)[(y * bw + x) * f.bytes], bw * f.bytes);
                }
                [e endEncoding];
            } else if (what < 8) {   // into a buffer
                Read d = {nil, Pair{0, f.bytes, 64}[r(0, 2)], r(0, 1) ? row : (row + 63) & ~63ul, row, cy, {}};
                d.b = [dev newBufferWithLength:d.first + d.pitch * cy options:MTLResourceStorageModeShared];
                known(d.b);
                id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                [e copyFromTexture:a.t sourceSlice:s sourceLevel:l sourceOrigin:from sourceSize:size toBuffer:d.b destinationOffset:d.first destinationBytesPerRow:d.pitch
                    destinationBytesPerImage:d.pitch * cy];
                [e endEncoding];
                for (NSUInteger k = 0; k < cy; ++k) d.want.insert(d.want.end(), &a.at(s, l)[((y + k) * bw + x) * f.bytes], &a.at(s, l)[((y + k) * bw + x) * f.bytes] + row);
                back.push_back(d);
            } else {   // shaders, of the texture itself or of a view, also one with the other kind of numbers
                const bool other = r(0, 1), sub = levels > 1 || slices > 1;
                id<MTLTexture> v = a.t;
                const bool whole = sub && a.known[0] && r(0, 1);   // with all its levels and slices, as a shader usually has it: this one looks at the first
                if (whole) {
                    const bool draw = r(0, 1);
                    shaders(cb, v, draw);
                    for (int k = 0; k < (draw ? 2 : 1); ++k) shown.push_back({logical(a.at(0, 0), f.turned), a.tiles, strstr(f.name, "sRGB") != nullptr});
                    continue;
                }
                if (sub) v = [a.t newTextureViewWithPixelFormat:other ? f.view : f.f textureType:MTLTextureType2D levels:NSMakeRange(l, 1) slices:NSMakeRange(s, 1)];
                else if (other) v = [a.t newTextureViewWithPixelFormat:f.view];
                if (!v) { wrong("no view"); continue; }
                [sKeepAll addObject:v];
                const bool draw = r(0, 1);
                shaders(cb, v, draw);
                for (int k = 0; k < (draw ? 2 : 1); ++k) shown.push_back({logical(a.at(s, l), f.turned), a.tiles, strstr(other && f.view != f.f ? strstr(f.name, "sRGB") ? "" : "sRGB" : f.name, "sRGB") != nullptr});
            }
        }
        NSError *said = finish(cb);
        if (said && !error) error = said;
        for (const Read &d : back) for (NSUInteger k = 0; k < d.rows; ++k, ++reads) badReads += memcmp((uint8_t *)d.b.contents + d.first + k * d.pitch, &d.want[k * d.row], d.row) != 0;
        if (sSaw.size() != shown.size()) wrong(std::to_string(sSaw.size()) + " shaders ran and not " + std::to_string(shown.size()));
        for (size_t i = 0; i < std::min(sSaw.size(), shown.size()); ++i, ++looks) {
            badLooks += sSaw[i].pixels != shown[i].want;
            badLay += sSaw[i].tiles != shown[i].tiles || (f.block == 1 && sSaw[i].srgb != shown[i].srgb);
        }
        sSaw.clear();
    }
    std::string ways;
    int tiled = 0;
    for (const auto &[k, n] : sWays) ways += ", " + k + " x" + std::to_string(n), tiled += k.find("tiles") != std::string::npos ? n : 0;
    if ((tiled != 0) != p[0].tiles) wrong(p[0].tiles ? "nothing was in tiles" : "something was in tiles");
    char more[300];
    snprintf(more, sizeof more, "%zu of %zu rows read wrong, %zu of %zu shaders saw something else, %zu not in the tiles or rows expected; %s;", badReads, reads, badLooks, looks, badLay,
             error ? error.localizedDescription.UTF8String : "no error");
    check(name + ", " + std::to_string(reads) + " rows read, " + std::to_string(looks) + " shaders" + ways, !badReads && !badLooks && !badLay && !error, more);
}

// Which ones: the descriptor the shader gets says it.
static void list(void) {
    struct Case { const char *name; int from; void (^make)(MTLTextureDescriptor *); };   // from: the switch that puts it in tiles, 0: it always was, 3: never
    const Case all[] = {
        {"the petals' masks, 512x512 RGBA8", 1, ^(MTLTextureDescriptor *) {}},
        {"256x256", 1, ^(MTLTextureDescriptor *d) { d.width = d.height = 256; }},
        {"255x512", 3, ^(MTLTextureDescriptor *d) { d.width = 255; }},
        {"512x255", 3, ^(MTLTextureDescriptor *d) { d.height = 255; }},
        {"8192x256", 1, ^(MTLTextureDescriptor *d) { d.width = 8192; d.height = 256; }},
        {"256x8192, all smaller levels", 1, ^(MTLTextureDescriptor *d) { d.width = 256; d.height = 8192; d.mipmapLevelCount = 14; }},
        {"8193x256", 3, ^(MTLTextureDescriptor *d) { d.width = 8193; d.height = 256; }},
        {"256x8193", 3, ^(MTLTextureDescriptor *d) { d.width = 256; d.height = 8193; }},
        {"256x256 R8, 64 KiB", 3, ^(MTLTextureDescriptor *d) { d.width = d.height = 256; d.pixelFormat = MTLPixelFormatR8Unorm; }},
        {"320x256 R8", 1, ^(MTLTextureDescriptor *d) { d.width = 320; d.height = 256; d.pixelFormat = MTLPixelFormatR8Unorm; }},
        {"272x256 R8, rows of 4 1/4 times 64 bytes", 2, ^(MTLTextureDescriptor *d) { d.width = 272; d.height = 256; d.pixelFormat = MTLPixelFormatR8Unorm; }},
        {"528x512, rows of 33 times 64 bytes", 1, ^(MTLTextureDescriptor *d) { d.width = 528; }},
        {"520x512, rows of 32 1/2 times 64 bytes", 2, ^(MTLTextureDescriptor *d) { d.width = 520; }},
        {"520x512 RGBA16F, 65 times", 1, ^(MTLTextureDescriptor *d) { d.width = 520; d.pixelFormat = MTLPixelFormatRGBA16Float; }},
        {"600x512, all smaller levels", 2, ^(MTLTextureDescriptor *d) { d.width = 600; d.mipmapLevelCount = 10; }},
        {"Shared", 3, ^(MTLTextureDescriptor *d) { d.storageMode = MTLStorageModeShared; }},
        {"no usage given", 3, ^(MTLTextureDescriptor *d) { d.usage = MTLTextureUsageUnknown; }},
        {"a shader may write", 3, ^(MTLTextureDescriptor *d) { d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; }},
        {"views with any format", 3, ^(MTLTextureDescriptor *d) { d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView; }},
        {"not to be changed for the GPU", 3, ^(MTLTextureDescriptor *d) { d.allowGPUOptimizedContents = NO; }},
        {"all smaller levels, as the petals' masks have them", 1, ^(MTLTextureDescriptor *d) { d.mipmapLevelCount = 10; d.pixelFormat = MTLPixelFormatR8Unorm; }},
        {"smaller levels", 1, ^(MTLTextureDescriptor *d) { d.mipmapLevelCount = 4; }},
        {"an array", 2, ^(MTLTextureDescriptor *d) { d.textureType = MTLTextureType2DArray; d.arrayLength = 3; }},
        {"an array of one", 2, ^(MTLTextureDescriptor *d) { d.textureType = MTLTextureType2DArray; }},
        {"a cube", 2, ^(MTLTextureDescriptor *d) { d.textureType = MTLTextureTypeCube; }},
        {"3D", 0, ^(MTLTextureDescriptor *d) { d.textureType = MTLTextureType3D; d.depth = 4; }},
        {"RGB10A2", 2, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatRGB10A2Unorm; }},
        {"RGBA32F", 2, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatRGBA32Float; }},
        {"R16F", 2, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatR16Float; }},
        {"BC7", 2, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatBC7_RGBAUnorm; }},
        {"ASTC 8x8, 64 KiB", 3, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatASTC_8x8_LDR; }},
        {"ASTC 8x8, larger", 2, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatASTC_8x8_LDR; d.width = 1024; }},
        {"PVRTC", 3, ^(MTLTextureDescriptor *d) { d.pixelFormat = MTLPixelFormatPVRTC_RGBA_4BPP; }},
    };
    sPixels = false;
    sKeepAll = [NSMutableArray array];
    const auto tiles = [&](id<MTLTexture> t) {
        known(canvas);
        known(t);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        shaders(cb, t, false);
        NSError *e = finish(cb);
        if (e || sSaw.size() != 1) { wrong(e ? e.localizedDescription.UTF8String : "no shader ran"); sSaw.clear(); return false; }
        const bool is = sSaw[0].tiles;
        sSaw.clear();
        return is;
    };
    const auto plain = [] {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:512 height:512 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead;
        return d;
    };
    for (const Case &c : all) {
        MTLTextureDescriptor *d = plain();
        c.make(d);
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        const bool is = t && tiles(t), want = sMode >= c.from;
        check(std::string(c.name) + ": " + (want ? "tiles" : "rows"), t && is == want, t ? is ? "tiles" : "rows" : "nil");
    }
    {
        MTLTextureDescriptor *d = plain();
        MTLHeapDescriptor *h = [MTLHeapDescriptor new];
        h.storageMode = MTLStorageModePrivate;
        h.size = 4 << 20;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:h];
        id<MTLTexture> t = [heap newTextureWithDescriptor:d];
        check("in a heap: rows", t && !tiles(t));
        d.storageMode = MTLStorageModeShared;
        id<MTLBuffer> b = [dev newBufferWithLength:512 * 512 * 4 options:MTLResourceStorageModeShared];
        t = [b newTextureWithDescriptor:d offset:0 bytesPerRow:512 * 4];
        check("on a buffer: rows", t && !tiles(t));
        const Surface s = surface(512, 512, false, 0, "s");
        t = [dev newTextureWithDescriptor:d iosurface:s.s plane:0];
        check("on an IOSurface: rows", t && !tiles(t));
    }
    // The CPU has no business in a Private texture; nothing may happen. The driver has a way of its own for up to 256 KiB.
    for (const MTLPixelFormat f : {MTLPixelFormatRGBA8Unorm, MTLPixelFormatR8Unorm}) {
        const NSUInteger row = f == MTLPixelFormatR8Unorm ? 512 : 2048, all = row * 512;
        MTLTextureDescriptor *d = plain();
        d.pixelFormat = f;
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        std::vector<uint8_t> bytes(all, 7);
        void *cpu;
        uint64_t size;
        nm_v2_host_test_memory(t, &cpu, &size);
        const std::string kib = std::to_string(all / 1024) + " KiB: ";
        check(kib + "not mapped for the CPU", t && !cpu);
        [t replaceRegion:MTLRegionMake2D(0, 0, 512, 512) mipmapLevel:0 withBytes:bytes.data() bytesPerRow:row];
        [t getBytes:bytes.data() bytesPerRow:row fromRegion:MTLRegionMake2D(0, 0, 512, 512) mipmapLevel:0];
        check(kib + "the CPU does not see it", std::count(bytes.begin(), bytes.end(), 7) == (long)bytes.size());
        check(kib + "as much memory as in rows, or a little more", t.allocatedSize >= all && t.allocatedSize <= all + 16384, std::to_string(t.allocatedSize));
    }
    sPixels = true;
}

int main(int argc, char **argv) {
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char *mode = getenv("NATIVE_METAL_TILES_READ");
    if (mode) sMode = atoi(mode);
    const int rounds = argc > 1 ? atoi(argv[1]) : 2;
    const uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 1;
    static Program app;
    nm_v2_host_test_set_transient(note);
    @autoreleasepool {
        app.start();
        app.here();
        dev = app.dev; queue = app.queue;
        id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(dev, "looks", MTLFunctionTypeKernel, nullptr, 0, NO);
        nm_v2_host_test_set_shader(f, nullptr, 0, 0, 1);
        kernel = [dev newComputePipelineStateWithFunction:f error:nil];
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "v", MTLFunctionTypeVertex, nullptr, 0u, NO);
        d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, "f", MTLFunctionTypeFragment, nullptr, 0u, YES);
        nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 0u, 0u, 1);
        nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, 0u, 0u, 1);
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        drawing = [dev newRenderPipelineStateWithDescriptor:d error:nil];
        MTLTextureDescriptor *c = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:32 height:32 mipmapped:NO];
        c.usage = MTLTextureUsageRenderTarget;
        c.storageMode = MTLStorageModePrivate;
        canvas = [dev newTextureWithDescriptor:c];
        nm_v2_host_test_set_gpu(gpu);
        sOther = ran; sOtherDraw = drew; sOtherBlit = copied;
        list();
    }
    static const NSUInteger kSizes[][2] = {{256, 260}, {300, 257}, {320, 401}, {512, 256}, {257, 401}, {200, 300}};
    for (int i = 0; i < rounds; ++i) for (const Format &f : kFormats) @autoreleasepool {
        const NSUInteger *s = kSizes[(size_t)(i + (int)seed) % 6], *q = kSizes[(size_t)(i + (int)seed + 1) % 5];
        const std::string end = ", round " + std::to_string(i);
        const NSUInteger k = f.block > 1 && f.bytes == 8 ? 2 : 1;   // 8 bytes for 16 pixels: more of them, or it is less than 64 KiB
        copies(seed + (uint32_t)i, f, s[0] * k, s[1] * k, 1, 1, std::string(f.name) + " " + std::to_string(s[0] * k) + "x" + std::to_string(s[1] * k) + end);
        copies(seed + 200 + (uint32_t)i, f, q[0] * k, q[1] * k, 5, 1, std::string(f.name) + ", 5 levels" + end);
        if (sMode != 1) copies(seed + 100 + (uint32_t)i, f, q[0] * k, q[1] * k, 3, 2, std::string(f.name) + ", 3 levels, 2 slices" + end);
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}

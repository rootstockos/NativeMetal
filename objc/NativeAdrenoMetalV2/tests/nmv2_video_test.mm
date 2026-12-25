// SPDX-License-Identifier: BSD-2-Clause-Patent
// Video textures (formats from 500 on) return RGB. The GPU is the one of nmv2_xr10_test.mm, which runs the command stream on the memory of the driver and
// follows the caches; here it also does what the driver's video shader does. A pass samples the video into a w30r surface, and the pixels there are
// compared with what the planes held when the command buffer ran.
// The shader itself was compared with Apple's conversion on a Mac's GPU; see NMV2Video.h.
// Argument "off": no picture may be made. With NATIVE_METAL_VIDEO_DRAW=0 a compute shader has to make them all, otherwise a draw.
#define NMV2_VIDEO_TEST 1
#include "nmv2_xr10_test.mm"
#include "../NMV2Video.h"

extern "C" id<MTLComputePipelineState> nm_v2_host_test_video_pipeline[2];
extern "C" id<MTLRenderPipelineState> nm_v2_host_test_video_draw[4];
extern "C" uint32_t nm_v2_host_test_video_fail;
extern "C" void nm_v2_host_test_video(uint32_t *pictures, uint64_t *bytes);

struct Kind { uint32_t code, format; bool full, half; uint32_t bytes, planes, second; };
static const Kind kKinds[] = {{'420v', 500, false, true, 1, 2, 0}, {'420f', 500, true, true, 1, 2, 0}, {'x420', 505, false, true, 2, 2, 0}, {'xf20', 505, true, true, 2, 2, 0},
                              {'422v', 502, false, false, 1, 2, 0}, {'422f', 502, true, false, 1, 2, 0}, {'x422', 506, false, false, 2, 2, 0}, {'xf22', 506, true, false, 2, 2, 0},
                              {'yuvs', 501, false, false, 1, 1, 0}, {'yuvf', 501, true, false, 1, 1, 0}, {'2vuy', 562, false, false, 1, 1, 1}};
struct Video {
    IOSurfaceRef s;
    Kind kind;
    uint32_t w, h, cw, ch, matrix;
    std::string name;
    uint8_t *plane(size_t p) const { return (uint8_t *)(kind.planes == 1 ? IOSurfaceGetBaseAddress(s) : IOSurfaceGetBaseAddressOfPlane(s, p)); }
    size_t row(size_t p) const { return kind.planes == 1 ? IOSurfaceGetBytesPerRow(s) : IOSurfaceGetBytesPerRowOfPlane(s, p); }
    uint32_t bytes(size_t p) const { return kind.planes == 1 ? 2 * w : p ? 2 * cw * kind.bytes : w * kind.bytes; }   // of a row
    void show(uint32_t seed) const {   // a new frame
        std::mt19937 rnd(seed);
        IOSurfaceLock(s, 0, nullptr);
        for (size_t p = 0; p < kind.planes; ++p) for (uint32_t y = 0; y < (p ? ch : h); ++y) for (uint32_t x = 0; x < bytes(p); x += kind.bytes) {
            const uint16_t v = (uint16_t)((rnd() & 1023) << 6);
            if (kind.bytes == 2) memcpy(plane(p) + y * row(p) + x, &v, 2);
            else plane(p)[y * row(p) + x] = (uint8_t)(v >> 8);
        }
        IOSurfaceUnlock(s, 0, nullptr);
    }
};
struct Planes { const uint8_t *at[2]; size_t row[2]; uint32_t cw, ch, bytes, planes, second; };   // what the shader reads
static float unit(const uint8_t *p, uint32_t bytes) { uint16_t v; if (bytes == 1) return (float)*p / 255; memcpy(&v, p, 2); return (float)v / 65535; }
static float color(const Planes &p, uint32_t k, float x, float y) {   // the linear filter of the texture unit, or what the shader does itself
    x -= 0.5f; y -= 0.5f;
    const int x0 = (int)floorf(x), y0 = (int)floorf(y);
    const float u = x - x0, v = y - y0;
    const auto at = [&](int i, int j) {
        const size_t cx = (size_t)std::min(std::max(i, 0), (int)p.cw - 1), cy = (size_t)std::min(std::max(j, 0), (int)p.ch - 1);
        return p.planes == 1 ? unit(p.at[0] + cy * p.row[0] + cx * 4 + 2 * k + 1 - p.second, 1) : unit(p.at[1] + cy * p.row[1] + (cx * 2 + k) * p.bytes, p.bytes);
    };
    return (at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v) + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v;
}
static void convert(const Planes &p, const NMV2VideoNumbers &n, uint32_t px, uint32_t py, uint8_t out[4]) {
    const float cx = (px + 0.5f) * n.scale[0] * p.cw, cy = (py + 0.5f) * n.scale[1] * p.ch;
    const uint8_t *y = p.at[0] + py * p.row[0] + (p.planes == 1 ? 2 * px + p.second : px * p.bytes);
    const float v[4] = {unit(y, p.bytes), color(p, 0, cx, cy), color(p, 1, cx, cy), 1};
    uint32_t c[3];
    for (int i = 0; i < 3; ++i) {
        float sum = 0;
        for (int k = 0; k < 4; ++k) sum += v[k] * n.rows[i][k];
        c[i] = (uint32_t)(fminf(fmaxf(sum, 0), 1) * (p.bytes == 2 ? 1023 : 255) + 0.5f);
    }
    const uint32_t ten = 3u << 30 | c[2] << 20 | c[1] << 10 | c[0], eight = 255u << 24 | c[2] << 16 | c[1] << 8 | c[0];
    memcpy(out, p.bytes == 2 ? &ten : &eight, 4);
}
static std::set<uint64_t> sPictures;   // every address a picture ever had
static uint32_t sDrawn, sComputed;     // which way they were made
static uint64_t sCopier;               // a shader of the test that reads a picture
static bool sLearn;
static void convert(uint64_t set, const Image &to, uint32_t w, uint32_t h, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int who) {
    const Image y = image(set + 64 * 32);
    const bool pairs = y.format == 15, ten = to.format == kTen;
    const Image c = pairs ? Image{} : image(set + 64 * 33);
    const uint32_t *b = (const uint32_t *)at(set, 64);
    NMV2VideoNumbers n;
    memcpy(&n, at(b[0] | (uint64_t)(b[1] & 0x1ffff) << 32, sizeof n), sizeof n);
    if ((!pairs && (y.format != (ten ? kR16 : 3) || c.format != (ten ? kRg16 : 15) || !c.linear)) || (to.format != kBytes && !ten) || !y.linear || y.w != w || y.h != h || n.second > pairs) {
        char t[160];
        snprintf(t, sizeof t, "the video shader with formats 0x%x 0x%x 0x%x, %ux%u for %ux%u", y.format, c.format, to.format, y.w, y.h, w, h);
        wrong(t);
        return;
    }
    if (!find(sGpuOnly, to.va, 1)) { sOwn.emplace_back((size_t)to.pitch * h, 0x7e); sGpuOnly[to.va] = {(uint64_t)to.pitch * h, sOwn.back().data()}; }
    sPictures.insert(to.va);
    sSpace->names[to.va] = name(y.va);
    sLog.push_back("rgb " + name(y.va));
    const uint32_t bytes = ten ? 2 : 1, luma = w * (pairs ? 2 : bytes), colors = c.w * 2 * bytes;
    for (uint32_t r = y0; r <= y1; ++r) {
        touch(y.va + (uint64_t)r * y.pitch, luma, false, kShader);
        touch(to.va + (uint64_t)r * to.pitch + x0 * 4, (x1 - x0 + 1) * 4, true, who);
    }
    for (uint32_t r = 0; r < c.h; ++r) touch(c.va + (uint64_t)r * c.pitch, colors, false, kShader);
    const Planes p2 = {{at(y.va, (uint64_t)y.pitch * (h - 1) + luma), pairs ? nullptr : at(c.va, (uint64_t)c.pitch * (c.h - 1) + colors)}, {y.pitch, c.pitch},
                       pairs ? w / 2 : c.w, pairs ? h : c.h, bytes, pairs ? 1u : 2u, n.second};
    uint8_t *out = at(to.va, (uint64_t)to.pitch * h);
    for (uint32_t r = y0; r <= y1; ++r) for (uint32_t x = x0; x <= x1; ++x) convert(p2, n, x, r, out + (size_t)r * to.pitch + x * 4);
}
static bool video(uint64_t shader, uint64_t set, uint32_t w, uint32_t h, const uint32_t *p) {
    for (uint64_t k : sSpace->kernels) if (k == shader) return false;
    if (sSpace->kernels.size() < 4) return false;
    if (sLearn) { sLearn = false; sCopier = shader; return true; }
    if (p[1] != (w + 7) / 8 || p[2] != (h + 7) / 8 || p[3] != 1) wrong("groups of the video shader");
    if (shader == sCopier) {
        const Image from = image(set + 64 * 32), to = image(set + 64 * 33);
        if (from.format != kBytes || to.format != kHalf) { wrong("the test's copy has other textures"); return true; }
        gpuOnly(to);
        sLog.push_back("copy " + name(from.va));
        for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) setHalves(pixel(to, x, y, true, kShader), turned(unorm(pixel(from, x, y, false, kShader)), from.channels));
        return true;
    }
    const Image to = image(set + 64 * 34);
    ++sComputed;
    if (to.w != w || to.h != h) wrong("the video shader writes a picture of another size");
    convert(set, to, w, h, 0, 0, w - 1, h - 1, kShader);
    return true;
}
static bool drawn(std::map<uint32_t, uint32_t> &r, uint32_t vertices) {
    const uint32_t format = r[0x8822] & 0xff;   // 0x37: 10:10:10:2 as a target
    const Image to = {r[0x8825] | (uint64_t)r[0x8826] << 32, 0, 0, format == 0x37 ? kTen : format, r[0x8823] << 6, !(r[0x8822] >> 8 & 3)};
    if (to.format != kBytes && to.format != kTen) return false;
    const uint64_t set = (r[0xab0a] | (uint64_t)r[0xab0b] << 32) & ~63ull;
    const Image y = image(set + 64 * 32);
    if (vertices != 3 || (r[0x8820] >> 7 & 15) != 15) wrong("a video draw with " + std::to_string(vertices) + " vertices");
    if ((r[0x8240] & 0x7fff7fff) || (r[0x8241] & 0xffff) != y.w - 1 || r[0x8241] >> 16 != y.h - 1) wrong("a video draw that does not cover its picture");
    ++sDrawn;
    const uint64_t flags = r[0x8903] | (uint64_t)r[0x8904] << 32;   // of the compressed memory: they are set once, before the first pass
    if (((uint64_t)y.w * y.h >= 16384 && y.h >= 16) != !to.linear) wrong("a video draw into the wrong kind of memory");
    if (!to.linear && !find(sFlags, flags, 1)) wrong("compressed memory whose flags nobody has set");
    const uint32_t x0 = r[0x8270] & 0xffff, y0 = r[0x8270] >> 16;
    convert(set, to, y.w, y.h, x0, y0, std::min(r[0x8271] & 0xffff, y.w - 1), std::min(r[0x8271] >> 16, y.h - 1), kPass);
    return true;
}

static Video film(uint32_t w, uint32_t h, const Kind &kind, uint32_t matrix, const char *name) {
    const uint32_t cw = (w + 1) / 2, ch = kind.half ? (h + 1) / 2 : h, row = ((w + 1) * (kind.planes == 1 ? 2 : kind.bytes) + 127) & ~127u, second = (row * h + 16383) & ~16383u;
    const auto plane = [&](uint32_t pw, uint32_t ph, uint32_t bytes, uint32_t offset) {
        return @{(id)kIOSurfacePlaneWidth: @(pw), (id)kIOSurfacePlaneHeight: @(ph), (id)kIOSurfacePlaneBytesPerElement: @(bytes * kind.bytes), (id)kIOSurfacePlaneBytesPerRow: @(row),
                 (id)kIOSurfacePlaneOffset: @(offset), (id)kIOSurfacePlaneSize: @(row * ph)};
    };
    Video v = {IOSurfaceCreate((__bridge CFDictionaryRef)(kind.planes == 1 ? @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @(kind.code),
        (id)kIOSurfaceBytesPerElement: @2, (id)kIOSurfaceBytesPerRow: @(row)} : @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @(kind.code),
        (id)kIOSurfacePlaneInfo: @[plane(w, h, 1, 0), plane(cw, ch, 2, second)], (id)kIOSurfaceAllocSize: @(second + ((row * ch + 16383) & ~16383u))})), kind, w, h, cw, ch, matrix, name};
    if (!v.s) abort();
    if (matrix) IOSurfaceSetValue(v.s, CFSTR("IOSurfaceYCbCrMatrix"), matrix == 1 ? CFSTR("ITU_R_709_2") : matrix == 9 ? CFSTR("ITU_R_2020") : CFSTR("ITU_R_601_4"));
    v.show(sSeed++);
    return v;
}
static NSMutableArray *sKeep;
static id<MTLComputePipelineState> sCopy;
static id<MTLTexture> bare(id<MTLDevice> dev, const Video &v, MTLPixelFormat f, NSUInteger plane) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:plane ? v.cw : v.w height:plane ? v.ch : v.h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    return [dev newTextureWithDescriptor:d iosurface:v.s plane:plane];
}
static id<MTLTexture> on(id<MTLDevice> dev, const Video &v) {
    for (NSUInteger p = 0; p < v.kind.planes; ++p) {   // the same memory under the same address
        id<MTLTexture> t = bare(dev, v, v.kind.bytes == 2 ? (p ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm) : p || v.kind.planes == 1 ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm, p);
        void *cpu;
        uint64_t bytes;
        const uint64_t va = nm_v2_host_test_memory(t, &cpu, &bytes);
        note(va, v.plane(p), v.row(p) * (p ? v.ch : v.h));
        sSpace->names[va] = v.name + (p ? " colors" : "");
        [sKeep addObject:t];
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)v.kind.format width:v.w height:v.h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    return [dev newTextureWithDescriptor:d iosurface:v.s plane:0];
}
static std::vector<uint8_t> want(const Video &v) {
    const NMV2VideoNumbers n = nmv2_video_numbers((int32_t)v.matrix, v.kind.full, 8 * v.kind.bytes - (v.kind.bytes == 2 ? 6 : 0), v.cw, v.ch, v.kind.half);
    const Planes p = {{v.plane(0), v.kind.planes == 2 ? v.plane(1) : nullptr}, {v.row(0), v.kind.planes == 2 ? v.row(1) : 0}, v.cw, v.ch, v.kind.bytes, v.kind.planes, v.kind.second};
    std::vector<uint8_t> out((size_t)v.w * v.h * 4);
    for (uint32_t y = 0; y < v.h; ++y) for (uint32_t x = 0; x < v.w; ++x) convert(p, n, x, y, &out[(size_t)(y * v.w + x) * 4]);
    return out;
}
static std::string pixels(const Surface &s, const std::vector<uint8_t> &rgb, MTLScissorRect r, bool ten = false) {
    size_t bad = 0;
    for (uint32_t y = (uint32_t)r.y; y < r.y + r.height; ++y) for (uint32_t x = (uint32_t)r.x; x < r.x + r.width; ++x)
        bad += !(s.get(x, y) == codes((ten ? tens : unorm)(&rgb[(size_t)(y * s.w + x) * 4]), false, false));
    return bad ? std::to_string(bad) + " pixels are wrong" : "";
}
static void expect(const std::string &what, const std::string &have, const std::string &should, const std::string &bad = "") {
    check(what, have == should && bad.empty(), "\"" + have + "\", want \"" + should + "\". " + bad);
}
static uint32_t pictures(uint64_t *bytes = nullptr) { uint32_t n; uint64_t b; nm_v2_host_test_video(&n, &b); if (bytes) *bytes = b; return n; }

static void frames(const Kind &kind, uint32_t matrix, uint32_t w, uint32_t h) {
    const std::string which = std::string{(char)(kind.code >> 24), (char)(kind.code >> 16), (char)(kind.code >> 8), (char)kind.code} + " as " + std::to_string(kind.format) + (kind.full ? " full" : " video") + " range, matrix " + std::to_string(matrix) + ", " + std::to_string(w) + "x" + std::to_string(h) + ": ";
    const Video a = film(w, h, kind, matrix, "A"), b = film(w, h, kind, matrix, "B");
    const Surface s = surface(w, h, false, 0, "S");
    id<MTLTexture> ta = on(app.dev, a), tb = on(app.dev, b), ts = on(app.dev, s, kFormat[2]);
    if (!ta || !tb) { check(which + "a texture", false); return; }
    check(which + "the texture tells what was asked for", ta.pixelFormat == (MTLPixelFormat)kind.format && ta.width == w && ta.height == h && ta.iosurface == a.s);
    const MTLScissorRect all = {0, 0, w, h}, top = {0, 0, w, (h + 1) / 2}, low = {0, h / 2, w, h - h / 2};
    log();
    sFirst = 0;
    for (int frame = 0; frame < 5; ++frame) @autoreleasepool {   // the same texture, new frames between the command buffers
        if (frame) a.show(sSeed++);
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
        app.sample(e, ta, ts, all);
        app.sample(e, ta, ts, all);
        [e endEncoding];
        run(cb);
        const std::string l = log();
        if (frame == 0 || frame == 4) expect(which + "frame " + std::to_string(frame), l, "rgb A, clear, draw A, draw A, pack S", pixels(s, want(a), all, kind.bytes == 2));
        else if (!pixels(s, want(a), all, kind.bytes == 2).empty()) check(which + "a frame", false, pixels(s, want(a), all, kind.bytes == 2));
    }
    check(which + "new memory is prepared once", sFirst <= 1, std::to_string(sFirst));
    {   // bound in the middle of a pass, two films, and a second pass
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
        app.fill(e, ts, all, 1);
        app.sample(e, ta, ts, top);
        app.sample(e, tb, ts, low);
        [e endEncoding];
        e = app.pass(cb, ts, MTLLoadActionLoad);
        app.sample(e, tb, ts, top);
        [e endEncoding];
        run(cb);
        expect(which + "two films in a pass, one again in the next", log(), "rgb A, rgb B, clear, draw, draw A, draw B, draw B, pack S", pixels(s, want(b), all, kind.bytes == 2));
    }
    {   // the frame is written after the command buffer was recorded, but before it is committed
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
        app.sample(e, ta, ts, all);
        [e endEncoding];
        a.show(sSeed++);
        run(cb);
        expect(which + "a frame that comes after recording", log(), "rgb A, clear, draw A, pack S", pixels(s, want(a), all, kind.bytes == 2));
    }
    CFRelease(a.s); CFRelease(b.s); CFRelease(s.s);
}
static void rest(void) {
    const Video a = film(64, 32, kKinds[0], 1, "A");
    const Surface s = surface(64, 32, false, 0, "S");
    const MTLScissorRect all = {0, 0, 64, 32};
    id<MTLTexture> ts = on(app.dev, s, kFormat[2]);
    @autoreleasepool {
        id<MTLTexture> ta = on(app.dev, a);
        for (bool fromTexture : {false, true}) {   // a frame copied into textures of the planes that say ShaderRead alone, and shown in the same command buffer
            const Video b = film(64, 32, kKinds[0], 1, "B");
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLBlitCommandEncoder> c = [cb blitCommandEncoder];
            for (NSUInteger p = 0; p < 2; ++p) {
                const NSUInteger w = p ? b.cw : b.w, h = p ? b.ch : b.h, row = 1024;
                id<MTLBuffer> up = [app.dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
                for (NSUInteger y = 0; y < h; ++y) memcpy((uint8_t *)up.contents + y * row, b.plane(p) + y * b.row(p), b.bytes(p));
                id<MTLTexture> to = bare(app.dev, a, p ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm, p);
                if (fromTexture) {
                    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:to.pixelFormat width:w height:h mipmapped:NO];
                    d.storageMode = MTLStorageModeShared;
                    id<MTLTexture> t = [up newTextureWithDescriptor:d offset:0 bytesPerRow:row];
                    [c copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toTexture:to destinationSlice:0
                          destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                } else [c copyFromBuffer:up sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * h sourceSize:MTLSizeMake(w, h, 1) toTexture:to destinationSlice:0
                                 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            [c endEncoding];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.sample(e, ta, ts, all);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const std::string what = fromTexture ? "a frame copied from textures into planes the GPU may only read" : "a frame copied from a buffer into planes the GPU may only read";
            check(what + " is taken", cb.status == MTLCommandBufferStatusCompleted, cb.error.description.UTF8String ?: "");
            bool same = true;
            for (size_t p = 0; p < 2; ++p) for (uint32_t y = 0; y < (p ? b.ch : b.h); ++y) same &= !memcmp(a.plane(p) + y * a.row(p), b.plane(p) + y * b.row(p), b.bytes(p));
            check(what + " arrives", same);
            check(what + " is shown", pixels(s, want(b), all).empty(), pixels(s, want(b), all));
            log();
            CFRelease(b.s);
        }
        {   // the planes themselves stay what they are
            const uint32_t n = pictures();
            id<MTLTexture> y = bare(app.dev, a, MTLPixelFormatR8Unorm, 0), c = bare(app.dev, a, MTLPixelFormatRG8Unorm, 1);
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            [e setFragmentTexture:y atIndex:0];
            [e setFragmentTexture:c atIndex:1];
            app.fill(e, ts, all, 1);
            [e endEncoding];
            run(cb);
            expect("textures of the planes are not converted", log(), "clear, draw, pack S", pictures() == n ? "" : "another picture");
        }
        {   // bound in a compute encoder that is open, after a dispatch
            id<MTLTexture> half = [app.dev newTextureWithDescriptor:[&] {
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:64 height:32 mipmapped:NO];
                d.storageMode = MTLStorageModePrivate;
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
                return d; }()];
            void *cpu;
            uint64_t bytes;
            sSpace->names[nm_v2_host_test_memory(half, &cpu, &bytes)] = "H";
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:app.write];
            [e setTexture:half atIndex:1];
            [e dispatchThreads:MTLSizeMake(64, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e setTexture:ta atIndex:0];
            [e dispatchThreads:MTLSizeMake(64, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            run(cb);
            expect("bound in the middle of a compute encoder", log(), "write H, rgb A, write H");
            for (MTLDispatchType how : {MTLDispatchTypeSerial, MTLDispatchTypeConcurrent}) {   // no pass at all but the last one, which shows what the shader read
                a.show(sSeed++);
                cb = [app.queue commandBuffer];
                e = [cb computeCommandEncoderWithDispatchType:how];
                [e setComputePipelineState:sCopy];
                [e setTexture:ta atIndex:0];
                [e setTexture:half atIndex:1];
                [e dispatchThreads:MTLSizeMake(64, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
                id<MTLRenderCommandEncoder> last = app.pass(cb, ts, MTLLoadActionClear);
                app.sample(last, half, ts, all);
                [last endEncoding];
                run(cb);
                expect(how == MTLDispatchTypeSerial ? "read by a compute shader" : "read by a compute shader in a concurrent encoder", log(), "rgb A, copy A, clear, draw H, pack S", pixels(s, want(a), all));
            }
        }
        for (uint32_t why : {4u, 8u}) for (bool open : {true, false}) if (nm_v2_host_test_video_draw[0]) {   // the draw fails, and the compute shader makes the picture; before a pass, and in an encoder
            nm_v2_host_test_video_fail = why;
            sDrawn = sComputed = 0;
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            if (!open) { id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder]; [c setTexture:ta atIndex:0]; [c endEncoding]; }
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.fill(e, ts, all, 1);
            app.sample(e, ta, ts, all);
            [e endEncoding];
            nm_v2_host_test_video_fail = 0;
            run(cb);
            expect(why == 4 ? "a draw that cannot be recorded" : "a draw that is not there", log(), why == 4 ? "rgb A, rgb A, clear, draw, draw A, pack S" : "rgb A, clear, draw, draw A, pack S", pixels(s, want(a), all) + (sComputed == 1 ? "" : "no compute shader"));
            sComputed = 0;
        }
        if (nm_v2_host_test_video_draw[0]) @autoreleasepool {   // the compute shader's picture goes back into the pool as well, and a draw must not get it
            const Video big = film(176, 144, kKinds[0], 1, "A");
            const Surface wide = surface(176, 144, false, 0, "S");
            id<MTLTexture> from = on(app.dev, big), to = on(app.dev, wide, kFormat[2]);
            const auto show = [&](NSMutableArray *all) {
                id<MTLCommandBuffer> cb = [app.queue commandBuffer];
                id<MTLRenderCommandEncoder> e = app.pass(cb, to, MTLLoadActionClear);
                app.sample(e, from, to, (MTLScissorRect){0, 0, 176, 144});
                [e endEncoding];
                [all addObject:cb];
            };
            @autoreleasepool {
                nm_v2_host_test_video_fail = 4;
                NSMutableArray *one = [NSMutableArray array];
                show(one);
                nm_v2_host_test_video_fail = 0;
                run(one[0]);
            }
            log();
            sComputed = 0;
            NSMutableArray *three = [NSMutableArray array];   // more than the pool has of the right kind
            for (int i = 0; i < 3; ++i) show(three);
            std::string all;
            for (id<MTLCommandBuffer> cb in three) { run(cb); all += log() + "; "; }
            expect("drawn again after a picture of the compute shader", all, "rgb A, clear, draw A, pack S; rgb A, clear, draw A, pack S; rgb A, clear, draw A, pack S; ", pixels(wide, want(big), {0, 0, 176, 144}) + (sComputed ? "a compute shader" : ""));
            CFRelease(big.s); CFRelease(wide.s);
        }
        {   // through a handle
            const uint64_t handle = [ta gpuResourceID]._impl, plane = [bare(app.dev, a, MTLPixelFormatR8Unorm, 0) gpuResourceID]._impl;
            for (int i = 0; i < 2; ++i) {
                id<MTLCommandBuffer> cb = [app.queue commandBuffer];
                id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
                [e useResource:ta usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                app.fill(e, ts, all, 1);
                [e useResource:ta usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [e endEncoding];
                run(cb);
            }
            expect("through an argument buffer", log(), "rgb A, clear, draw, pack S, rgb A, clear, draw, pack S",
                   handle && plane && handle != plane && handle == [ta gpuResourceID]._impl ? "" : "the handle is not that of one picture");
        }
        {   // a view with other channels
            id<MTLTexture> view = [ta newTextureViewWithPixelFormat:(MTLPixelFormat)500 textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)
                swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleOne)];
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            if (view) app.sample(e, view, ts, all);
            [e endEncoding];
            run(cb);
            std::vector<uint8_t> turned = want(a);
            for (size_t i = 0; i < turned.size(); i += 4) { const uint8_t r = turned[i], g = turned[i + 1], b = turned[i + 2]; turned[i] = b; turned[i + 1] = r; turned[i + 2] = g; }
            expect("a view with other channels", log(), "rgb A, clear, draw A, pack S", pixels(s, turned, all));
        }
        // What cannot be done does not cost the frame: the command buffer ends well, and everything else in it is there.
        for (uint32_t why : {1u, 2u}) for (bool turned : {false, true}) {
            const std::string what = why == 1 ? "no memory for a picture" : "the shader is not recorded";
            id<MTLTexture> from = turned ? [ta newTextureViewWithPixelFormat:(MTLPixelFormat)500 textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)
                swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleZero, MTLTextureSwizzleBlue, MTLTextureSwizzleOne, MTLTextureSwizzleOne)] : ta;
            nm_v2_host_test_video_fail = why;
            const MTLScissorRect top = {0, 0, 64, 16};
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.fill(e, ts, all, 1);
            app.sample(e, from, ts, top);
            app.sample(e, from, ts, top);
            [e endEncoding];
            nm_v2_host_test_video_fail = 0;
            if (why == 2) {   // half of the work is there in this test; the real one stops in between
                [cb commit];
                [cb waitUntilCompleted];
                check(what + ": the command buffer goes on", cb.status == MTLCommandBufferStatusCompleted, cb.error.description.UTF8String ?: "");
            } else run(cb);
            std::vector<uint8_t> grey(64 * 32 * 4, 255);
            for (size_t i = 0; i < 64 * 16; ++i) for (int k = 0; k < 3; ++k) {
                const uint8_t y = a.plane(0)[i / 64 * a.row(0) + i % 64];
                grey[i * 4 + (size_t)k] = !turned || k == 1 ? y : k ? 255 : 0;
            }
            for (uint32_t y = 16; y < 32; ++y) for (uint32_t x = 0; x < 64; ++x) if (!(s.get(x, y) == s.get(0, 16))) { check(what + ": the rest of the pass", false); y = 32; break; }
            const std::string l = log(), end = "clear, draw, draw A, draw A, pack S";
            expect(what + (turned ? ", other channels" : "") + ": grey", l.size() > end.size() ? l.substr(l.size() - end.size()) : l, end, pixels(s, grey, top));
        }
        for (const Kind &k : kKinds) @autoreleasepool {   // Y lies elsewhere in every kind
            const std::string code{(char)(k.code >> 24), (char)(k.code >> 16), (char)(k.code >> 8), (char)k.code};
            const Video v = film(64, 32, k, 1, "V"), to = film(64, 32, k, 1, "W");
            id<MTLTexture> tv = on(app.dev, v), tw = on(app.dev, to);
            nm_v2_host_test_video_fail = 1;
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.sample(e, tv, ts, all);
            [e endEncoding];
            nm_v2_host_test_video_fail = 0;
            run(cb);
            size_t bad = 0;
            for (uint32_t y = 0; y < 32; ++y) for (uint32_t x = 0; x < 64; ++x) {
                const float g = unit(v.plane(0) + y * v.row(0) + (k.planes == 1 ? 2 * x + k.second : x * k.bytes), k.bytes);
                bad += !(s.get(x, y) == codes({{g, g, g, 1}}, false, false));
            }
            log();
            check(code + " without memory for a picture is grey", !bad, std::to_string(bad) + " pixels are wrong");
            nm_v2_host_test_set_gpu(nullptr);
            cb = [app.queue commandBuffer];
            id<MTLBlitCommandEncoder> c = [cb blitCommandEncoder];
            [c copyFromTexture:tv sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 32, 1) toTexture:tw destinationSlice:0
                destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [c endEncoding];
            run(cb);
            nm_v2_host_test_set_gpu(gpu);
            log();
            bool same = true;
            for (size_t p = 0; p < k.planes; ++p) for (uint32_t y = 0; y < (p ? v.ch : v.h); ++y) same = same && !memcmp(v.plane(p) + y * v.row(p), to.plane(p) + y * to.row(p), v.bytes(p));
            check(code + " copied", same);
            CFRelease(v.s);
            CFRelease(to.s);
        }
        {   // and the next command buffer is right again
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.sample(e, ta, ts, all);
            [e endEncoding];
            run(cb);
            expect("after that", log(), "rgb A, clear, draw A, pack S", pixels(s, want(a), all));
        }
        const auto still = [&](const char *what, void (^record)(id<MTLCommandBuffer>)) {   // the work of `record` and a normal picture in one command buffer
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            record(cb);
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.sample(e, ta, ts, all);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            log();
            check(what, cb.status == MTLCommandBufferStatusCompleted && !cb.error, cb.error.description.UTF8String ?: "");
        };
        id<MTLBuffer> memory = [app.dev newBufferWithLength:64 * 32 * 4 options:MTLResourceStorageModeShared];
        const MTLOrigin zero = MTLOriginMake(0, 0, 0);
        nm_v2_host_test_set_gpu(nullptr);
        still("a copy into a buffer", ^(id<MTLCommandBuffer> cb) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromTexture:ta sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:MTLSizeMake(64, 32, 1) toBuffer:memory destinationOffset:0
                destinationBytesPerRow:256 destinationBytesPerImage:256 * 32];
            [e endEncoding];
        });
        still("a copy from a buffer", ^(id<MTLCommandBuffer> cb) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromBuffer:memory sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:256 * 32 sourceSize:MTLSizeMake(64, 32, 1) toTexture:ta destinationSlice:0
                destinationLevel:0 destinationOrigin:zero];
            [e endEncoding];
        });
        still("a copy into a texture of another format", ^(id<MTLCommandBuffer> cb) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromTexture:ta sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:MTLSizeMake(64, 32, 1) toTexture:ts destinationSlice:0 destinationLevel:0
                destinationOrigin:zero];
            [e endEncoding];
        });
        for (bool resolve : {false, true}) still(resolve ? "a pass that resolves into a video texture" : "a pass that draws into a video texture", ^(id<MTLCommandBuffer> cb) {
            MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
            d.colorAttachments[0].texture = ta;
            if (resolve) {
                MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];
                t.textureType = MTLTextureType2DMultisample;
                t.sampleCount = 4;
                t.storageMode = MTLStorageModePrivate;
                t.usage = MTLTextureUsageRenderTarget;
                d.colorAttachments[0].texture = [app.dev newTextureWithDescriptor:t];
                d.colorAttachments[0].resolveTexture = ta;
            }
            d.colorAttachments[0].loadAction = MTLLoadActionClear;
            d.colorAttachments[0].storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
            check("there is an encoder", e != nil);
            [e endEncoding];
        });
        {   // a copy of a whole frame, and of a part of it; the driver does it without the GPU here
            const Video b = film(64, 32, kKinds[0], 1, "B"), odd = film(97, 63, kKinds[0], 1, "C"), to = film(97, 63, kKinds[0], 1, "D");
            id<MTLTexture> tb = on(app.dev, b), tc = on(app.dev, odd), td = on(app.dev, to);
            struct Part { id<MTLTexture> from, to; const Video *a, *b; MTLOrigin o, t; MTLSize n; };
            const Part parts[] = {{ta, tb, &a, &b, zero, zero, {64, 32, 1}}, {tc, td, &odd, &to, zero, zero, {97, 63, 1}},
                                  {tc, td, &odd, &to, {32, 16, 0}, {64, 32, 0}, {33, 31, 1}}, {ta, td, &a, &to, {2, 4, 0}, {10, 20, 0}, {30, 16, 1}}};
            for (const Part &p : parts) {
                p.a->show(sSeed++);
                p.b->show(sSeed++);
                std::vector<uint8_t> have[2];
                for (size_t k = 0; k < 2; ++k) {
                    const size_t rows = k ? p.b->ch : p.b->h, half = k ? 2 : 1, w = k ? p.b->cw : p.b->w, bytes = k ? 2 : 1;
                    have[k].assign(p.b->plane(k), p.b->plane(k) + p.b->row(k) * rows);
                    for (size_t y = 0; y < (p.n.height + half - 1) / half && p.t.y / half + y < rows; ++y) for (size_t x = 0; x < (p.n.width + half - 1) / half && p.t.x / half + x < w; ++x)
                        memcpy(&have[k][(p.t.y / half + y) * p.b->row(k) + (p.t.x / half + x) * bytes],
                               p.a->plane(k) + (p.o.y / half + y) * p.a->row(k) + (p.o.x / half + x) * bytes, bytes);
                }
                id<MTLCommandBuffer> cb = [app.queue commandBuffer];
                id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                [e copyFromTexture:p.from sourceSlice:0 sourceLevel:0 sourceOrigin:p.o sourceSize:p.n toTexture:p.to destinationSlice:0 destinationLevel:0 destinationOrigin:p.t];
                [e endEncoding];
                run(cb);
                log();
                std::string bad;
                for (size_t k = 0; k < 2; ++k) if (memcmp(have[k].data(), p.b->plane(k), have[k].size())) bad += k ? "colors " : "Y ";
                check("a copy of " + std::to_string(p.n.width) + "x" + std::to_string(p.n.height) + " between video textures", bad.empty(), bad + "wrong");
            }
            for (const Video *v : {&b, &odd, &to}) CFRelease(v->s);
        }
        nm_v2_host_test_set_gpu(gpu);
        log();
        {   // several command buffers that nobody has waited for, each with its own picture
            sPictures.clear();
            NSMutableArray *open = [NSMutableArray array];
            for (int i = 0; i < 5; ++i) {
                id<MTLCommandBuffer> cb = [app.queue commandBuffer];
                id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
                app.sample(e, ta, ts, all);
                [e endEncoding];
                [open addObject:cb];
            }
            const uint32_t together = pictures();
            for (id<MTLCommandBuffer> cb in open) run(cb);
            check("five command buffers at once have five pictures", sPictures.size() == 5 && together >= 5, std::to_string(sPictures.size()));
            log();
        }
    }
    @autoreleasepool {
        [sKeep removeAllObjects];
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        [cb commit];
        [cb waitUntilCompleted];
    }
    check("no picture stays when the last video texture is gone", pictures() == 0, std::to_string(pictures()));
    // What a film takes: surfaces that take turns, as a decoder hands them out, and two command buffers on their way.
    for (const auto &size : {std::pair<uint32_t, uint32_t>{1920, 1080}, {3840, 2160}}) @autoreleasepool {
        std::vector<Video> pool;
        NSMutableArray *textures = [NSMutableArray array], *open = [NSMutableArray array];
        for (int i = 0; i < 6; ++i) { pool.push_back(film(size.first, size.second, kKinds[0], 1, "F")); [textures addObject:on(app.dev, pool.back())]; }
        nm_v2_host_test_set_gpu(nullptr);
        uint32_t most = 0;
        uint64_t bytes = 0, now;
        for (int i = 0; i < 24; ++i) @autoreleasepool {
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            app.sample(e, textures[(NSUInteger)i % 6], ts, all);
            [e endEncoding];
            [open addObject:cb];
            if (open.count == 3) { [open[0] commit]; [open[0] waitUntilCompleted]; [open removeObjectAtIndex:0]; }
            most = std::max(most, pictures(&now));
            bytes = std::max(bytes, now);
        }
        for (id<MTLCommandBuffer> cb in open) { [cb commit]; [cb waitUntilCompleted]; }
        nm_v2_host_test_set_gpu(gpu);
        printf("%ux%u: six surfaces take turns, up to three command buffers at once: at most %u pictures, %.1f MB\n", size.first, size.second, most, bytes / 1048576.0);
        check("not a picture for every surface", most <= 4, std::to_string(most));
        for (Video &v : pool) CFRelease(v.s);
        [sKeep removeAllObjects];
        log();
    }
}
int main(int argc, char **argv) {
    const bool off = argc > 1 && !strcmp(argv[1], "off");
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    setenv("NATIVE_METAL_XR10", "1", 1);
    setenv("NATIVE_METAL_VIDEO_RGB", off ? "0" : "1", 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nm_v2_host_test_set_transient(note);
    sKeep = [NSMutableArray array];
    @autoreleasepool {
        app.start();
        for (int pairs = 0; pairs < 2; ++pairs) {
            id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(app.dev, pairs ? "video_pairs" : "video_planes", MTLFunctionTypeKernel, nullptr, 0, NO);
            nm_v2_host_test_set_shader(f, nullptr, 0, 0, pairs ? 5 : 7);
            nm_v2_host_test_set_written_textures(f, 4);
            nm_v2_host_test_video_pipeline[pairs] = [app.dev newComputePipelineStateWithFunction:f error:nil];
        }
        const char *way = getenv("NATIVE_METAL_VIDEO_DRAW");
        const bool draws = !way || way[0] != '0';
        for (uint32_t i = 0; draws && i < 4; ++i) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = nm_v2_host_test_make_reflected_fn(app.dev, "video_corners", MTLFunctionTypeVertex, nullptr, 0u, NO);
            d.fragmentFunction = nm_v2_host_test_make_reflected_fn(app.dev, i & 1 ? "video_pairs_drawn" : "video_planes_drawn", MTLFunctionTypeFragment, nullptr, 0u, NO);
            nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
            nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, 0u, 0u, i & 1 ? 1 : 3);
            d.colorAttachments[0].pixelFormat = i & 2 ? MTLPixelFormatRGB10A2Unorm : MTLPixelFormatRGBA8Unorm;
            nm_v2_host_test_video_draw[i] = [app.dev newRenderPipelineStateWithDescriptor:d error:nil];
            if (!nm_v2_host_test_video_draw[i]) check("a pipeline for the draw", false);
        }
        id<MTLFunction> copier = nm_v2_host_test_make_reflected_fn(app.dev, "copy", MTLFunctionTypeKernel, nullptr, 0, NO);
        nm_v2_host_test_set_shader(copier, nullptr, 0, 0, 3);
        nm_v2_host_test_set_written_textures(copier, 2);
        sCopy = [app.dev newComputePipelineStateWithFunction:copier error:nil];
        app.here();
        nm_v2_host_test_set_gpu(gpu);
        for (bool wide : {false, true}) {   // the addresses of the other shaders
            const Surface s = surface(8, 8, wide, 0, "A");
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            [app.pass(cb, on(app.dev, s, wide ? kFormat[0] : kFormat[2]), MTLLoadActionLoad) endEncoding];
            run(cb);
        }
        {   // and of the test's own
            const Surface s = surface(8, 8, false, 0, "A");
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:app.write];
            [e setTexture:on(app.dev, s, kFormat[2]) atIndex:1];
            [e dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            run(cb);
            sOther = video;
            sOtherDraw = drawn;
            sLearn = true;
            cb = [app.queue commandBuffer];
            e = [cb computeCommandEncoder];
            [e setComputePipelineState:sCopy];
            [e setTexture:on(app.dev, s, kFormat[2]) atIndex:1];
            [e dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            run(cb);
        }
        log();
        if (off) {
            const Video a = film(64, 32, kKinds[0], 1, "A");
            id<MTLTexture> t = on(app.dev, a);
            const Surface s = surface(64, 32, false, 0, "S");
            id<MTLTexture> ts = on(app.dev, s, kFormat[2]);
            id<MTLCommandBuffer> cb = [app.queue commandBuffer];
            id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
            [e setFragmentTexture:t atIndex:0];
            app.fill(e, ts, {0, 0, 64, 32}, 1);
            [e endEncoding];
            run(cb);
            expect("switched off: no conversion", log(), "clear, draw, pack S", t && !pictures() ? "" : "a picture was made");
            return sFailed != 0;
        }
        for (const Kind &k : kKinds) for (uint32_t m : {0u, 1u, 9u}) @autoreleasepool { frames(k, m, 64, 32); }
        for (const Kind &k : kKinds) @autoreleasepool { frames(k, 6, k.planes == 1 ? 98 : 97, 63); }
        for (const Kind &k : {kKinds[0], kKinds[2], kKinds[8]}) @autoreleasepool { frames(k, 1, 176, 144); }   // large enough to be compressed
        check(draws ? "every picture was drawn" : "a compute shader made every picture", draws ? sDrawn && !sComputed : sComputed && !sDrawn, std::to_string(sDrawn) + " and " + std::to_string(sComputed));
        rest();
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}

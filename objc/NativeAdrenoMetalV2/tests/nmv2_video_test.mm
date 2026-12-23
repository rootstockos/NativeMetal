// SPDX-License-Identifier: BSD-2-Clause-Patent
// Video textures (formats from 500 on) return RGB. The GPU is the one of nmv2_xr10_test.mm, which runs the command stream on the memory of the driver and
// follows the caches; here it also does what the driver's video shader does. A pass samples the video into a w30r surface, and the pixels there are
// compared with what the planes held when the command buffer ran.
// The shader itself was compared with Apple's conversion on a Mac's GPU; see NMV2Video.h.
// Argument "off": no picture may be made.
#define NMV2_VIDEO_TEST 1
#include "nmv2_xr10_test.mm"
#include "../NMV2Video.h"

extern "C" id<MTLComputePipelineState> nm_v2_host_test_video_pipeline;
extern "C" uint32_t nm_v2_host_test_video_fail;
extern "C" void nm_v2_host_test_video(uint32_t *pictures, uint64_t *bytes);

struct Kind { uint32_t code, format; bool full, half; };
static const Kind kKinds[] = {{'420v', 500, false, true}, {'420f', 500, true, true}};
struct Video {
    IOSurfaceRef s;
    Kind kind;
    uint32_t w, h, cw, ch, matrix;
    std::string name;
    uint8_t *plane(size_t p) const { return (uint8_t *)IOSurfaceGetBaseAddressOfPlane(s, p); }
    size_t row(size_t p) const { return IOSurfaceGetBytesPerRowOfPlane(s, p); }
    void show(uint32_t seed) const {   // a new frame
        std::mt19937 rnd(seed);
        IOSurfaceLock(s, 0, nullptr);
        for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) plane(0)[y * row(0) + x] = (uint8_t)rnd();
        for (uint32_t y = 0; y < ch; ++y) for (uint32_t x = 0; x < 2 * cw; ++x) plane(1)[y * row(1) + x] = (uint8_t)rnd();
        IOSurfaceUnlock(s, 0, nullptr);
    }
};
static float between(const uint8_t *p, size_t row, uint32_t w, uint32_t h, uint32_t k, float x, float y) {   // the linear filter of the texture unit
    x -= 0.5f; y -= 0.5f;
    const int x0 = (int)floorf(x), y0 = (int)floorf(y);
    const float u = x - x0, v = y - y0;
    const auto at = [&](int i, int j) { return (float)p[(size_t)std::min(std::max(j, 0), (int)h - 1) * row + (size_t)std::min(std::max(i, 0), (int)w - 1) * 2 + k] / 255; };
    return (at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v) + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v;
}
static void convert(const uint8_t *y, size_t yRow, const uint8_t *c, size_t cRow, uint32_t cw, uint32_t ch, const NMV2VideoNumbers &n, uint32_t px, uint32_t py, uint8_t out[4]) {
    const float cx = (px + 0.5f) * n.scale[0] * cw, cy = (py + 0.5f) * n.scale[1] * ch;
    const float v[4] = {(float)y[py * yRow + px] / 255, between(c, cRow, cw, ch, 0, cx, cy), between(c, cRow, cw, ch, 1, cx, cy), 1};
    for (int i = 0; i < 3; ++i) {
        float sum = 0;
        for (int k = 0; k < 4; ++k) sum += v[k] * n.rows[i][k];
        out[i] = (uint8_t)(fminf(fmaxf(sum, 0), 1) * 255 + 0.5f);
    }
    out[3] = 255;
}
static std::set<uint64_t> sPictures;   // every address a picture ever had
static bool video(uint64_t shader, uint64_t set, uint32_t w, uint32_t h, const uint32_t *p) {
    for (uint64_t k : sSpace->kernels) if (k == shader) return false;
    if (sSpace->kernels.size() < 4) return false;
    if (p[1] != (w + 7) / 8 || p[2] != (h + 7) / 8 || p[3] != 1) wrong("groups of the video shader");
    const Image y = image(set + 64 * 32), c = image(set + 64 * 33), to = image(set + 64 * 34);
    const uint32_t *b = (const uint32_t *)at(set, 64);
    NMV2VideoNumbers n;
    memcpy(&n, at(b[0] | (uint64_t)(b[1] & 0x1ffff) << 32, sizeof n), sizeof n);
    if (y.format != 3 || c.format != 15 || to.format != kBytes || !y.linear || !c.linear || y.w != w || y.h != h || to.w != w || to.h != h) {
        char t[160];
        snprintf(t, sizeof t, "the video shader with formats 0x%x 0x%x 0x%x, %ux%u %ux%u for %ux%u", y.format, c.format, to.format, y.w, y.h, to.w, to.h, w, h);
        wrong(t);
        return true;
    }
    if (!find(sGpuOnly, to.va, 1)) { sOwn.emplace_back((size_t)to.pitch * to.h, 0x7e); sGpuOnly[to.va] = {(uint64_t)to.pitch * to.h, sOwn.back().data()}; }
    sPictures.insert(to.va);
    sSpace->names[to.va] = name(y.va);
    sLog.push_back("rgb " + name(y.va));
    for (uint32_t r = 0; r < h; ++r) {
        touch(y.va + (uint64_t)r * y.pitch, w, false, kShader);
        touch(to.va + (uint64_t)r * to.pitch, w * 4, true, kShader);
    }
    for (uint32_t r = 0; r < c.h; ++r) touch(c.va + (uint64_t)r * c.pitch, c.w * 2, false, kShader);
    const uint8_t *luma = at(y.va, (uint64_t)y.pitch * (h - 1) + w), *colors = at(c.va, (uint64_t)c.pitch * (c.h - 1) + c.w * 2);
    uint8_t *out = at(to.va, (uint64_t)to.pitch * h);
    for (uint32_t r = 0; r < h; ++r) for (uint32_t x = 0; x < w; ++x) convert(luma, y.pitch, colors, c.pitch, c.w, c.h, n, x, r, out + (size_t)r * to.pitch + x * 4);
    return true;
}

static Video film(uint32_t w, uint32_t h, const Kind &kind, uint32_t matrix, const char *name) {
    const uint32_t cw = (w + 1) / 2, ch = kind.half ? (h + 1) / 2 : h, row = (w + 1 + 127) & ~127u, second = (row * h + 16383) & ~16383u;
    const auto plane = [&](uint32_t pw, uint32_t ph, uint32_t bytes, uint32_t offset) {
        return @{(id)kIOSurfacePlaneWidth: @(pw), (id)kIOSurfacePlaneHeight: @(ph), (id)kIOSurfacePlaneBytesPerElement: @(bytes), (id)kIOSurfacePlaneBytesPerRow: @(row),
                 (id)kIOSurfacePlaneOffset: @(offset), (id)kIOSurfacePlaneSize: @(row * ph)};
    };
    Video v = {IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @(kind.code),
        (id)kIOSurfacePlaneInfo: @[plane(w, h, 1, 0), plane(cw, ch, 2, second)], (id)kIOSurfaceAllocSize: @(second + ((row * ch + 16383) & ~16383u))}), kind, w, h, cw, ch, matrix, name};
    if (!v.s) abort();
    if (matrix) IOSurfaceSetValue(v.s, CFSTR("IOSurfaceYCbCrMatrix"), matrix == 1 ? CFSTR("ITU_R_709_2") : matrix == 9 ? CFSTR("ITU_R_2020") : CFSTR("ITU_R_601_4"));
    v.show(sSeed++);
    return v;
}
static NSMutableArray *sKeep;
static id<MTLTexture> bare(id<MTLDevice> dev, const Video &v, MTLPixelFormat f, NSUInteger plane) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:plane ? v.cw : v.w height:plane ? v.ch : v.h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    return [dev newTextureWithDescriptor:d iosurface:v.s plane:plane];
}
static id<MTLTexture> on(id<MTLDevice> dev, const Video &v) {
    for (NSUInteger p = 0; p < 2; ++p) {   // the same memory under the same address
        id<MTLTexture> t = bare(dev, v, p ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm, p);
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
    const NMV2VideoNumbers n = nmv2_video_numbers((int32_t)v.matrix, v.kind.full, 8, v.cw, v.ch, v.kind.half);
    std::vector<uint8_t> out((size_t)v.w * v.h * 4);
    for (uint32_t y = 0; y < v.h; ++y) for (uint32_t x = 0; x < v.w; ++x) convert(v.plane(0), v.row(0), v.plane(1), v.row(1), v.cw, v.ch, n, x, y, &out[(size_t)(y * v.w + x) * 4]);
    return out;
}
static std::string pixels(const Surface &s, const std::vector<uint8_t> &rgb, MTLScissorRect r) {
    size_t bad = 0;
    for (uint32_t y = (uint32_t)r.y; y < r.y + r.height; ++y) for (uint32_t x = (uint32_t)r.x; x < r.x + r.width; ++x)
        bad += !(s.get(x, y) == codes(unorm(&rgb[(size_t)(y * s.w + x) * 4]), false, false));
    return bad ? std::to_string(bad) + " pixels are wrong" : "";
}
static void expect(const std::string &what, const std::string &have, const std::string &should, const std::string &bad = "") {
    check(what, have == should && bad.empty(), "\"" + have + "\", want \"" + should + "\". " + bad);
}
static uint32_t pictures(uint64_t *bytes = nullptr) { uint32_t n; uint64_t b; nm_v2_host_test_video(&n, &b); if (bytes) *bytes = b; return n; }

static void frames(const Kind &kind, uint32_t matrix, uint32_t w, uint32_t h) {
    const std::string which = std::to_string(kind.format) + (kind.full ? " full" : " video") + " range, matrix " + std::to_string(matrix) + ", " + std::to_string(w) + "x" + std::to_string(h) + ": ";
    const Video a = film(w, h, kind, matrix, "A"), b = film(w, h, kind, matrix, "B");
    const Surface s = surface(w, h, false, 0, "S");
    id<MTLTexture> ta = on(app.dev, a), tb = on(app.dev, b), ts = on(app.dev, s, kFormat[2]);
    if (!ta || !tb) { check(which + "a texture", false); return; }
    check(which + "the texture tells what was asked for", ta.pixelFormat == (MTLPixelFormat)kind.format && ta.width == w && ta.height == h && ta.iosurface == a.s);
    const MTLScissorRect all = {0, 0, w, h}, top = {0, 0, w, (h + 1) / 2}, low = {0, h / 2, w, h - h / 2};
    log();
    for (int frame = 0; frame < 5; ++frame) {   // the same texture, new frames between the command buffers
        if (frame) a.show(sSeed++);
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
        app.sample(e, ta, ts, all);
        app.sample(e, ta, ts, all);
        [e endEncoding];
        run(cb);
        const std::string l = log();
        if (frame == 0 || frame == 4) expect(which + "frame " + std::to_string(frame), l, "rgb A, clear, draw A, draw A, pack S", pixels(s, want(a), all));
        else if (!pixels(s, want(a), all).empty()) check(which + "a frame", false, pixels(s, want(a), all));
    }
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
        expect(which + "two films in a pass, one again in the next", log(), "rgb A, rgb B, clear, draw, draw A, draw B, draw B, pack S", pixels(s, want(b), all));
    }
    {   // the frame is written after the command buffer was recorded, but before it is committed
        id<MTLCommandBuffer> cb = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(cb, ts, MTLLoadActionClear);
        app.sample(e, ta, ts, all);
        [e endEncoding];
        a.show(sSeed++);
        run(cb);
        expect(which + "a frame that comes after recording", log(), "rgb A, clear, draw A, pack S", pixels(s, want(a), all));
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
        id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(app.dev, "video_planes", MTLFunctionTypeKernel, nullptr, 0, NO);
        nm_v2_host_test_set_shader(f, nullptr, 0, 0, 7);
        nm_v2_host_test_set_written_textures(f, 4);
        nm_v2_host_test_video_pipeline = [app.dev newComputePipelineStateWithFunction:f error:nil];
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
        }
        sOther = video;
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
        for (const Kind &k : kKinds) for (uint32_t m : {0u, 1u, 6u, 9u}) @autoreleasepool { frames(k, m, 64, 32); }
        @autoreleasepool { frames(kKinds[0], 1, 97, 63); }
        rest();
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}

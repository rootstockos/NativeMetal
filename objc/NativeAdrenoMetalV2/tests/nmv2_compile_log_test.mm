// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_LOG_COMPILES=1: a line for every pipeline that is made. With the shader compiler in the build, real shaders are compiled once and then taken
// from the cache; without it only who made what is looked at. Without the variable there is no line.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include "../NMV2Video.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4], uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" NSArray<NSString *> *nm_v2_host_test_compile_rows(void);

static int sFailed;
static void check(const char *what, bool ok, NSArray *rows) {
    printf("%s: %s%s%s\n", ok ? "PASS" : "FAIL", what, ok ? "" : ": ", ok ? "" : rows.description.UTF8String);
    sFailed += !ok;
}
struct Row { unsigned long long start, us, coldUs; char what[16], who[16]; unsigned cold, hit, join; std::string rest; };
static bool read(NSString *s, Row &r) {
    int at = 0;
    if (sscanf(s.UTF8String, "compile %llu %llu %15s %15s cold %u %llu hit %u join %u %n", &r.start, &r.us, r.what, r.who, &r.cold, &r.coldUs, &r.hit, &r.join, &at) != 8) return false;
    r.rest = s.UTF8String + at;
    return true;
}
static id<MTLFunction> function(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name, MTLFunctionType type) {
#ifndef NM_V2_NO_AIR_COMPILER
    (void)dev; (void)type;
    return [lib newFunctionWithName:@(name)];
#else
    (void)lib;
    id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(dev, name, type, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(f, nullptr, type == MTLFunctionTypeVertex, 0u, 0u);
    return f;
#endif
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        const bool off = argc > 1 && !strcmp(argv[1], "off");
        if (off) unsetenv("NATIVE_METAL_LOG_COMPILES"); else setenv("NATIVE_METAL_LOG_COMPILES", "1", 1);
        NSString *cache = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-compile-log-%d", getpid()]];
        setenv("NATIVE_METAL_CACHE_DIR", cache.UTF8String, 1);
#ifndef NM_V2_NO_AIR_COMPILER
        const bool compiler = true;
#else
        const bool compiler = false;
#endif
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        const auto library = [&]() -> id<MTLLibrary> { return compiler ? [dev newLibraryWithData:dispatch_data_create(kNMV2Video, sizeof kNMV2Video, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:nil] : nil; };
        const auto drawn = [&](id<MTLLibrary> lib, MTLPixelFormat format) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.label = @"film";
            d.vertexFunction = function(dev, lib, "video_corners", MTLFunctionTypeVertex);
            d.fragmentFunction = function(dev, lib, "video_planes_drawn", MTLFunctionTypeFragment);
            d.colorAttachments[0].pixelFormat = format;
            return d;
        };
        NSError *error = nil;
        const uint64_t before = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000u;
        id<MTLRenderPipelineState> first = [dev newRenderPipelineStateWithDescriptor:drawn(library(), MTLPixelFormatRGBA8Unorm) error:&error];
        const uint64_t after = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000u;
        NSArray<NSString *> *rows = nm_v2_host_test_compile_rows();
        if (!first) check("a pipeline", false, @[error ?: (id)@"nil"]);
        if (off) {
            check("no line without the variable", rows.count == 0, rows);
            [NSFileManager.defaultManager removeItemAtPath:cache error:nil];
            return sFailed != 0;
        }
        Row r;
        const auto is = [&](NSUInteger at, const char *what, const char *who) { return at < rows.count && read(rows[at], r) && !strcmp(r.what, what) && !strcmp(r.who, who); };
        for (NSString *s in rows) printf("  %s\n", s.UTF8String);
        check("a render pipeline on the main thread", rows.count == 1 && is(0, "render", "main") && r.start >= before && r.start <= after && r.us <= (after - before + 1) * 1000, rows);
        check("its names", r.rest.rfind("film: video_corners video_planes_drawn", 0) == 0, rows);
        check("its shaders are compiled", compiler ? r.cold >= 2 && !r.hit && r.coldUs && r.coldUs <= r.us && r.rest.find("; compiled video_corners video_planes_drawn") != std::string::npos : !r.cold && !r.hit, rows);

        std::thread([&] { @autoreleasepool { (void)[dev newRenderPipelineStateWithDescriptor:drawn(library(), MTLPixelFormatRGB10A2Unorm) error:nil]; } }).join();
        rows = nm_v2_host_test_compile_rows();
        check("on another thread, which waits; nothing is compiled a second time", rows.count == 1 && is(0, "render", "waits") && !r.cold && (r.hit >= 2) == compiler, rows);

        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        id<MTLFunction> kernel = function(dev, library(), "video_planes", MTLFunctionTypeKernel);
        [dev newComputePipelineStateWithFunction:kernel completionHandler:^(id<MTLComputePipelineState>, NSError *) { dispatch_semaphore_signal(done); }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        rows = nm_v2_host_test_compile_rows();
        check("a compute pipeline that nobody waits for", rows.count == 1 && is(0, "compute", "async") && r.cold == (compiler ? 1u : 0u) && r.rest.rfind("-: video_planes", 0) == 0, rows);

        id<MTLComputePipelineState> again = [dev newComputePipelineStateWithFunction:kernel error:nil];
        rows = nm_v2_host_test_compile_rows();
        check("the same function again is in memory", again && rows.count == 1 && is(0, "compute", "main") && !r.cold && !r.hit && !r.join, rows);

        if (compiler) {   // groups of one thread get a version of their own, at the dispatch
            id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            for (NSUInteger k = 0; k < 3; ++k) [e setTexture:[dev newTextureWithDescriptor:d] atIndex:k];
            const NMV2VideoNumbers n = {};
            [e setBytes:&n length:sizeof n atIndex:0];
            [e setComputePipelineState:again];
            [e dispatchThreads:MTLSizeMake(16, 16, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            rows = nm_v2_host_test_compile_rows();
            check("another version for a dispatch", rows.count == 1 && is(0, "dispatch", "main") && r.cold == 1, rows);
        }
        [NSFileManager.defaultManager removeItemAtPath:cache error:nil];
        printf(sFailed ? "%d FAILED\n" : "all passed\n", sFailed);
    }
    return sFailed != 0;
}

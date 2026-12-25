// SPDX-License-Identifier: BSD-2-Clause-Patent
// Which pipeline a dispatch runs when the last groups of dispatchThreads are only partly full. A kernel that asks for its group gets a second one, made once
// and only for such grids; everything else stays with the pipeline of the program. What the second one tells the threads: test_exact_groups.cpp.
// NATIVE_METAL_EXACT_GROUPS=0: there is never a second one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>
#include "../../../cpp/air-to-nir/tests/group_values_fixture.hpp"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NSArray<NSString *> *nm_v2_host_test_compile_rows(void);
extern "C" BOOL nm_v2_host_test_exact_groups(id<MTLComputeCommandEncoder> encoder, uint32_t grid[3], NSData **code);

static int sFailed;
static void check(const char *what, bool ok) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    sFailed += !ok;
}
int main() {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef NM_V2_NO_AIR_COMPILER
        printf("SKIP: no shader compiler in this build\n");
#else
        const char *set = getenv("NATIVE_METAL_EXACT_GROUPS");
        const bool on = !set || strcmp(set, "0");
        setenv("NATIVE_METAL_LOG_COMPILES", "1", 1);
        NSString *cache = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-exact-groups-%d", getpid()]];
        setenv("NATIVE_METAL_CACHE_DIR", cache.UTF8String, 1);
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        id<MTLLibrary> lib = [dev newLibraryWithData:dispatch_data_create(kGroupValues, kGroupValuesSize, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:nil];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> to = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        const auto pipeline = [&](const char *name) {
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:&e];
            if (!p) printf("  %s: %s\n", name, e.description.UTF8String);
            return p;
        };
        const auto edges = [] {   // how many second pipelines were made since the last call
            int n = 0;
            for (NSString *s in nm_v2_host_test_compile_rows()) n += [s containsString:@" edge "];
            return n;
        };
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> e = nil;
        NSData *code = nil;
        const auto begin = [&](id<MTLComputePipelineState> p) {
            cb = [queue commandBuffer];
            e = [cb computeCommandEncoder];
            [e setBuffer:to offset:0 atIndex:0];
            [e setComputePipelineState:p];
        };
        const auto end = [&] { [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; return cb.status == MTLCommandBufferStatusCompleted; };
        const auto threads = [&](MTLSize grid, MTLSize group) {   // whether it ran the second pipeline; -1: the grid did not arrive
            [e dispatchThreads:grid threadsPerThreadgroup:group];
            uint32_t g[3];
            const BOOL exact = nm_v2_host_test_exact_groups(e, g, &code);
            return g[0] == grid.width && g[1] == grid.height && g[2] == grid.depth ? (int)exact : -1;
        };
        const auto groups = [&](MTLSize n, MTLSize group) {
            [e dispatchThreadgroups:n threadsPerThreadgroup:group];
            uint32_t g[3];
            const BOOL exact = nm_v2_host_test_exact_groups(e, g, &code);
            return g[0] | g[1] | g[2] ? -1 : (int)exact;
        };
        const MTLSize k32 = MTLSizeMake(32, 32, 1), k8 = MTLSizeMake(8, 8, 1);

        id<MTLComputePipelineState> tell = pipeline("tell");
        check("a kernel that asks for everything about its group has a pipeline", tell != nil);
        if (!tell) return 1;
        begin(tell);
        check("whole groups: the pipeline of the program", threads(MTLSizeMake(64, 64, 1), k32) == 0 && groups(MTLSizeMake(3, 2, 1), k32) == 0 && threads(MTLSizeMake(64, 24, 1), k8) == 0);
        check("  and no second one is made", edges() == 0);
        (void)threads(MTLSizeMake(64, 64, 1), k32);
        NSData *const usual = code;
        check("a grid that does not fill the last groups: the second one", threads(MTLSizeMake(40, 37, 1), k32) == on);
        check("  which is made now", edges() == on);
        check("  and is compiled for it", usual.length && code.length && [code isEqualToData:usual] != on);
        check("whole groups after that: back to the first", threads(MTLSizeMake(64, 64, 1), k32) == 0);
        check("in height only", threads(MTLSizeMake(64, 33, 1), k32) == on);
        check("groups that are counted by the program: the first", groups(MTLSizeMake(3, 2, 1), k32) == 0);
        check("in depth only", threads(MTLSizeMake(8, 8, 3), MTLSizeMake(8, 8, 2)) == on);
        check("groups of 64 threads, for which there are versions of their own", threads(MTLSizeMake(21, 13, 1), k8) == on);
        [e setComputePipelineState:tell];
        check("the same pipeline set again", threads(MTLSizeMake(21, 13, 1), k8) == on && threads(MTLSizeMake(24, 16, 1), k8) == 0);
        check("a grid smaller than one group", threads(MTLSizeMake(3, 1, 1), k32) == on);
        check("it runs", end());
        (void)edges();   // the versions of the second one
        begin(tell);
        check("in the next command buffer", threads(MTLSizeMake(40, 37, 1), k32) == on);
        check("  nothing more is made", edges() == 0);
        check("  it runs", end());

        for (const char *name : {"place", "asked"}) {
            id<MTLComputePipelineState> p = pipeline(name);
            printf("%s\n", name);
            check("  a pipeline", p != nil);
            if (!p) continue;
            begin(p);
            check("  a kernel that does not ask for its group stays with the first", threads(MTLSizeMake(40, 37, 1), k32) == 0 && edges() == 0);
            check("  it runs", end());
        }

        id<MTLComputePipelineState> size = pipeline("only_size");
        (void)edges();
        std::atomic<int> second{0}, ran{0};
        std::vector<std::thread> all;
        for (int k = 0; k < 8; ++k) all.emplace_back([&] { @autoreleasepool {
            id<MTLCommandBuffer> c = [queue commandBuffer];
            id<MTLComputeCommandEncoder> x = [c computeCommandEncoder];
            [x setBuffer:to offset:0 atIndex:0];
            [x setComputePipelineState:size];
            for (int n = 0; n < 20; ++n) {
                uint32_t g[3];
                [x dispatchThreads:MTLSizeMake(33 + n, 5, 1) threadsPerThreadgroup:k32];
                second += nm_v2_host_test_exact_groups(x, g, nullptr);
            }
            [x endEncoding]; [c commit]; [c waitUntilCompleted];
            ran += c.status == MTLCommandBufferStatusCompleted;
        } });
        for (auto &t : all) t.join();
        printf("  %d of 160 dispatches with the second pipeline, %d of 8 command buffers done, %d made\n", second.load(), ran.load(), edges());
        check("eight threads at once", second == (on ? 160 : 0) && ran == 8);
        begin(size);
        check("  one pipeline is left", threads(MTLSizeMake(33, 5, 1), k32) == on && edges() == 0 && end());

        [NSFileManager.defaultManager removeItemAtPath:cache error:nil];
        printf(sFailed ? "%d FAILED\n" : "all passed\n", sFailed);
#endif
    }
    return sFailed != 0;
}

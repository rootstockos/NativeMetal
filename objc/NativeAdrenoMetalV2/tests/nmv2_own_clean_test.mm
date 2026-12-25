// SPDX-License-Identifier: BSD-2-Clause-Patent
// NM_V2_OWN_CLEAN: what is written back from the CPU's cache before a hand-in, in bytes. Own memory is write-combined, so once the kernel says so nothing of it
// is, nor of the command buffers; memory of the app (a surface, bytesNoCopy) is written back as ever. It is also as ever with a kernel that does not say it, for
// a view the kernel does not call write-combined, with NM_V2_OWN_CLEAN=1, and from the moment the kernel takes its word back.
// The kernel's part, in the test's transport: NM_MOCK_OWN_WC=1 says it, =cached says it but makes other views; without the variable it is an older kernel.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <vector>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_set_clean_note(void (*note)(uintptr_t at, size_t bytes));
extern "C" void nm_v2_host_test_take_back_own_wc(void);

static int sFailed;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

struct Range { uintptr_t at; size_t bytes, cleaned; };
static std::vector<Range *> sRanges;
static size_t sOther;   // command buffers, and memory the test does not know
static void note(uintptr_t at, size_t bytes) {
    size_t known = 0;
    for (Range *r : sRanges) {
        const uintptr_t from = std::max(at, r->at), to = std::min(at + bytes, r->at + r->bytes);
        if (from < to) r->cleaned += to - from, known += to - from;
    }
    sOther += bytes - std::min(known, bytes);
}
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static const size_t kBytes = 1 << 20;
static id<MTLBuffer> to;
struct Mine {
    id<MTLBuffer> b;
    Range r;
    explicit Mine(id<MTLBuffer> buffer) : b(buffer), r{(uintptr_t)buffer.contents, buffer.length, 0} { sRanges.push_back(&r); }
    ~Mine() { sRanges.erase(std::find(sRanges.begin(), sRanges.end(), &r)); }
};
static void handIn(NSArray<id<MTLBuffer>> *buffers, id<MTLTexture> texture = nil) {
    for (Range *r : sRanges) r->cleaned = 0;
    sOther = 0;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    for (id<MTLBuffer> b in buffers) [e copyFromBuffer:b sourceOffset:0 toBuffer:to destinationOffset:0 size:65536];
    if (texture)
        [e copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(256, 64, 1) toBuffer:to destinationOffset:65536
            destinationBytesPerRow:1024 destinationBytesPerImage:65536];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) check(std::string("a command buffer: ") + (cb.error.description.UTF8String ?: "?"), false);
}
int main() {
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    setenv("NM_MOCK_NO_COHERENCE", "1", 1);
    const std::string kernel = getenv("NM_MOCK_OWN_WC") ?: "", forced = getenv("NM_V2_OWN_CLEAN") ?: "0";
    const bool trusted = kernel == "1" && forced == "0";
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nm_v2_host_test_set_clean_note(note);
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        to = [dev newBufferWithLength:kBytes options:MTLResourceStorageModePrivate];
        Mine own([dev newBufferWithLength:kBytes options:MTLResourceStorageModeShared]), once([dev newBufferWithLength:kBytes options:MTLResourceStorageModeShared]);
        void *app = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        Mine theirs([dev newBufferWithBytesNoCopy:app length:kBytes options:MTLResourceStorageModeShared deallocator:nil]);
        IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @256, (id)kIOSurfaceHeight : @64, (id)kIOSurfaceBytesPerElement : @4,
                                                                    (id)kIOSurfaceBytesPerRow : @1024, (id)kIOSurfacePixelFormat : @(0x42475241)});
        Range surface{(uintptr_t)IOSurfaceGetBaseAddress(s), 65536, 0};
        sRanges.push_back(&surface);
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:64 mipmapped:NO];
        id<MTLTexture> picture = [dev newTextureWithDescriptor:d iosurface:s plane:0];
        const size_t ownExpected = trusted ? 0 : kBytes;
        for (int i = 0; i < 3; ++i) @autoreleasepool {
            const std::string frame = "hand-in " + std::to_string(i + 1);
            memset(own.b.contents, i + 1, kBytes);
            memset(app, i + 1, kBytes);
            IOSurfaceLock(s, 0, nullptr);
            memset(IOSurfaceGetBaseAddress(s), i + 1, 65536);
            IOSurfaceUnlock(s, 0, nullptr);
            handIn(@[ own.b, theirs.b ], picture);
            printf("%s: own %zu, bytesNoCopy %zu, surface %zu, other %zu bytes written back\n", frame.c_str(), own.r.cleaned, theirs.r.cleaned, surface.cleaned, sOther);
            check(frame + (trusted ? ": nothing of the own buffer" : ": all of the own buffer"), own.r.cleaned == ownExpected);
            check(frame + (trusted ? ": nothing of the command buffer" : ": the command buffer"), trusted ? !sOther : sOther > 0);
            check(frame + ": all of the app's memory", theirs.r.cleaned == kBytes);
            check(frame + ": all of the surface", surface.cleaned >= 65536);
        }
        @autoreleasepool {   // own memory that is also the app's: the import has to be written back, whoever made the memory
            Mine mine([dev newBufferWithLength:kBytes options:MTLResourceStorageModeShared]);
            memset(mine.b.contents, 7, kBytes);
            handIn(@[ mine.b ]);
            check("a buffer before it changes hands", mine.r.cleaned == ownExpected);
            id<MTLBuffer> import = ((uintptr_t)mine.b.contents & (getpagesize() - 1)) ? nil : [dev newBufferWithBytesNoCopy:mine.b.contents length:kBytes options:MTLResourceStorageModeShared deallocator:nil];
            check("its memory is imported", import != nil);
            if (import) {
                memset(import.contents, 8, kBytes);
                handIn(@[ import ]);
                check("the same memory as an import: all of it", mine.r.cleaned == kBytes);
                handIn(@[ mine.b ]);
                check("and through the own buffer as before", mine.r.cleaned == ownExpected);
            }
        }
        memset(once.b.contents, 9, kBytes);
        handIn(@[ once.b ]);
        check("a buffer handed in while the kernel is trusted", once.r.cleaned == ownExpected);
        nm_v2_host_test_take_back_own_wc();
        handIn(@[ theirs.b ]);   // the kernel says so in its status page with this one
        handIn(@[ theirs.b ]);
        check("the kernel takes its word back: what was not written back is, once", once.r.cleaned == (trusted ? kBytes : 0) && own.r.cleaned == (trusted ? kBytes : 0));
        for (int i = 0; i < 2; ++i) {
            memset(own.b.contents, 20 + i, kBytes);
            handIn(@[ own.b ]);
            check("and from then on own memory and command buffers as ever", own.r.cleaned == kBytes && sOther > 0 && !once.r.cleaned);
        }
        sRanges.pop_back();
        CFRelease(s);
    }
    printf("%s, %d failed\n", sFailed ? "FAILED" : "PASSED", sFailed);
    return sFailed ? 1 : 0;
}

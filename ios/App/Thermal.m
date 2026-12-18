// The SoC die temperature for the readiness gate: internal-pipette-clients'
// ios/Pipette/Pipette/Native/PipetteThermal.m (pipette_soc_temp), always compiled in. Private IOHID sensors,
// resolved with dlsym so the symbols cannot break the link: never submit this app to the App Store or TestFlight.
#import <Foundation/Foundation.h>

#include <dlfcn.h>
#include <stdint.h>

typedef struct __IOHIDEvent *HIDEventRef;
typedef struct __IOHIDServiceClient *HIDServiceClientRef;
typedef struct __IOHIDEventSystemClient *HIDEventSystemClientRef;

typedef HIDEventSystemClientRef (*CreateFn)(CFAllocatorRef);
typedef void (*SetMatchingFn)(HIDEventSystemClientRef, CFDictionaryRef);
typedef CFArrayRef (*CopyServicesFn)(HIDEventSystemClientRef);
typedef CFTypeRef (*CopyPropertyFn)(HIDServiceClientRef, CFStringRef);
typedef HIDEventRef (*CopyEventFn)(HIDServiceClientRef, int64_t, int32_t, int64_t);
typedef double (*EventFloatFn)(HIDEventRef, int32_t);

enum { kTemperatureEvent = 15, kTemperatureField = kTemperatureEvent << 16 };

// The hottest "PMU tdie*" sensor in degrees C, or -1 when the private symbols, the client or every sensor is
// unavailable.
double pipette_soc_temp(void) {
  CreateFn create = (CreateFn)dlsym(RTLD_DEFAULT, "IOHIDEventSystemClientCreate");
  SetMatchingFn setMatching = (SetMatchingFn)dlsym(RTLD_DEFAULT, "IOHIDEventSystemClientSetMatching");
  CopyServicesFn copyServices = (CopyServicesFn)dlsym(RTLD_DEFAULT, "IOHIDEventSystemClientCopyServices");
  CopyPropertyFn copyProperty = (CopyPropertyFn)dlsym(RTLD_DEFAULT, "IOHIDServiceClientCopyProperty");
  CopyEventFn copyEvent = (CopyEventFn)dlsym(RTLD_DEFAULT, "IOHIDServiceClientCopyEvent");
  EventFloatFn eventFloat = (EventFloatFn)dlsym(RTLD_DEFAULT, "IOHIDEventGetFloatValue");
  if (!create || !setMatching || !copyServices || !copyProperty || !copyEvent || !eventFloat) return -1;

  @autoreleasepool {
    HIDEventSystemClientRef client = create(kCFAllocatorDefault);
    if (!client) return -1;
    NSDictionary *match = @{@"PrimaryUsagePage" : @(0xff00), @"PrimaryUsage" : @(0x0005)};  // AppleVendor temperature
    setMatching(client, (__bridge CFDictionaryRef)match);
    CFArrayRef services = copyServices(client);
    double best = -1000;
    for (long i = 0, n = services ? CFArrayGetCount(services) : 0; i < n; i++) {
      HIDServiceClientRef s = (HIDServiceClientRef)CFArrayGetValueAtIndex(services, i);
      CFTypeRef name = copyProperty(s, CFSTR("Product"));
      const BOOL die = name && CFGetTypeID(name) == CFStringGetTypeID() && [(__bridge NSString *)name hasPrefix:@"PMU tdie"];
      if (name) CFRelease(name);
      if (!die) continue;  // one IPC round trip per sensor read
      HIDEventRef event = copyEvent(s, kTemperatureEvent, 0, 0);
      if (!event) continue;
      const double t = eventFloat(event, kTemperatureField);
      CFRelease(event);
      if (t > -50 && t < 150 && t > best) best = t;
    }
    if (services) CFRelease(services);
    CFRelease(client);
    return best > -1000 ? best : -1;
  }
}

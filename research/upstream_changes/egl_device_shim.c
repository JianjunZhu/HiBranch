/* Select the EGL device for headless preprocessing via EGL_DEVICE_ID. */
#define _GNU_SOURCE
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
EGLDisplay eglGetDisplay(EGLNativeDisplayType d) {
  EGLDisplay (*real)(EGLNativeDisplayType) = dlsym(RTLD_NEXT, "eglGetDisplay");
  const char* s = getenv("EGL_DEVICE_ID");
  if (!s || d != EGL_DEFAULT_DISPLAY) return real(d);
  PFNEGLQUERYDEVICESEXTPROC q = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
  PFNEGLGETPLATFORMDISPLAYEXTPROC g = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
  EGLDeviceEXT dev[32]; EGLint n = 0; int k = atoi(s);
  if (!q || !g || !q(32, dev, &n) || k < 0 || k >= n) { fprintf(stderr, "egl shim: device %d unavailable (n=%d)\n", k, n); exit(97); }
  return g(EGL_PLATFORM_DEVICE_EXT, dev[k], NULL);
}

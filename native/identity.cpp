// Stable, argument-free queries available in both libraries. Bump the API
// alongside torifuda/abi.py whenever the calling convention changes.
extern "C" int torifuda_api() { return 3; }
extern "C" const char* torifuda_build_id() { return TORIFUDA_BUILD_ID; }

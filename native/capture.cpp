// SoundFerry process-tree loopback helper. stdout = SF01 followed by mono s16le/16000.
#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <audiopolicy.h>
#include <wrl.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <vector>

using namespace Microsoft::WRL;
using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
constexpr int lost = 2, denied = 3, failed = 4;

static ULONGLONG created(HANDLE process) {
    FILETIME start, end, kernel, user;
    if (!GetProcessTimes(process, &start, &end, &kernel, &user)) return 0;
    return (static_cast<ULONGLONG>(start.dwHighDateTime) << 32) | start.dwLowDateTime;
}

static Handle openProcess(DWORD pid) {
    return Handle(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid), CloseHandle);
}

// Enumerate render sessions on all active endpoints, not only the default speakers.
static int listSessions() {
    ComPtr<IMMDeviceEnumerator> devices;
    ComPtr<IMMDeviceCollection> outputs;
    UINT count = 0;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                IID_PPV_ARGS(&devices))) ||
        FAILED(devices->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &outputs)) ||
        FAILED(outputs->GetCount(&count))) return failed;
    std::set<DWORD> seen;
    for (UINT i = 0; i < count; ++i) {
        ComPtr<IMMDevice> device;
        ComPtr<IAudioSessionManager2> manager;
        ComPtr<IAudioSessionEnumerator> sessions;
        int n = 0;
        if (FAILED(outputs->Item(i, &device)) ||
            FAILED(device->Activate(__uuidof(IAudioSessionManager2), CLSCTX_ALL, nullptr,
                                    reinterpret_cast<void**>(manager.GetAddressOf()))) ||
            FAILED(manager->GetSessionEnumerator(&sessions)) || FAILED(sessions->GetCount(&n))) continue;
        for (int j = 0; j < n; ++j) {
            ComPtr<IAudioSessionControl> session;
            ComPtr<IAudioSessionControl2> control;
            AudioSessionState state;
            DWORD pid = 0;
            if (FAILED(sessions->GetSession(j, &session)) || FAILED(session.As(&control)) ||
                FAILED(control->GetState(&state)) || state == AudioSessionStateExpired ||
                control->GetProcessId(&pid) != S_OK || !pid || !seen.insert(pid).second) continue;
            auto process = openProcess(pid);
            if (!process) continue;
            auto stamp = created(process.get());
            if (stamp && WaitForSingleObject(process.get(), 0) == WAIT_TIMEOUT)
                std::printf("%lu %llu\n", pid, stamp);
        }
    }
    return 0;
}

struct Activation : RuntimeClass<RuntimeClassFlags<ClassicCom>,
                                       IActivateAudioInterfaceCompletionHandler, FtmBase> {
    Handle ready{CreateEventW(nullptr, TRUE, FALSE, nullptr), CloseHandle};
    HRESULT result = E_PENDING;
    ComPtr<IAudioClient> client;

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* operation) override {
        ComPtr<IUnknown> object;
        HRESULT status = E_FAIL;
        result = operation->GetActivateResult(&status, &object);
        if (SUCCEEDED(result)) result = status;
        if (SUCCEEDED(result)) result = object ? object.As(&client) : E_POINTER;
        SetEvent(ready.get());
        return S_OK;
    }
};

static bool writeAll(const void* data, DWORD size) {
    DWORD written = 0;
    return WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), data, size, &written, nullptr) && written == size;
}

static int capture(DWORD pid, ULONGLONG stamp) {
    auto process = openProcess(pid);
    if (!process) return GetLastError() == ERROR_ACCESS_DENIED ? denied : lost;
    if (!stamp || created(process.get()) != stamp || WaitForSingleObject(process.get(), 0) != WAIT_TIMEOUT)
        return lost;
    AUDIOCLIENT_ACTIVATION_PARAMS params{};
    params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    params.ProcessLoopbackParams.TargetProcessId = pid;
    params.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;
    PROPVARIANT variant{};
    variant.vt = VT_BLOB;
    variant.blob.cbSize = sizeof(params);
    variant.blob.pBlobData = reinterpret_cast<BYTE*>(&params);
    auto handler = Make<Activation>();
    if (!handler || !handler->ready) return failed;
    ComPtr<IActivateAudioInterfaceAsyncOperation> operation;
    HRESULT hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        __uuidof(IAudioClient), &variant, handler.Get(), &operation);
    if (FAILED(hr)) return hr == E_ACCESSDENIED ? denied : failed;
    if (WaitForSingleObject(handler->ready.get(), 4500) != WAIT_OBJECT_0) return failed;
    if (FAILED(handler->result)) return handler->result == E_ACCESSDENIED ? denied : failed;
    auto client = handler->client;
    WAVEFORMATEX format{WAVE_FORMAT_PCM, 1, 16000, 32000, 2, 16, 0};
    Handle samples(CreateEventW(nullptr, FALSE, FALSE, nullptr), CloseHandle);
    const DWORD flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                        AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM;
    ComPtr<IAudioCaptureClient> input;
    if (!samples || FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 200000, 0, &format, nullptr)) ||
        FAILED(client->SetEventHandle(samples.get())) || FAILED(client->GetService(IID_PPV_ARGS(&input))) ||
        FAILED(client->Start())) return failed;
    if (WaitForSingleObject(process.get(), 0) != WAIT_TIMEOUT) return lost;
    if (!writeAll("SF01", 4)) return failed;
    HANDLE waits[] = {process.get(), samples.get()};
    std::vector<BYTE> buffer;
    for (;;) {
        DWORD event = WaitForMultipleObjects(2, waits, FALSE, 250);
        if (event == WAIT_OBJECT_0) { client->Stop(); return lost; }
        if (event == WAIT_FAILED) return failed;
        DWORD available;
        if (!PeekNamedPipe(GetStdHandle(STD_INPUT_HANDLE), nullptr, 0, nullptr, &available, nullptr)) return 0;
        if (event == WAIT_TIMEOUT) continue;
        for (;;) {
            BYTE* data = nullptr;
            UINT32 frames = 0;
            DWORD status = 0;
            hr = input->GetBuffer(&data, &frames, &status, nullptr, nullptr);
            if (hr == AUDCLNT_S_BUFFER_EMPTY) break;
            if (FAILED(hr)) return failed;
            DWORD bytes = frames * format.nBlockAlign;
            if (status & AUDCLNT_BUFFERFLAGS_SILENT) buffer.assign(bytes, 0);
            else buffer.assign(data, data + bytes);
            if (FAILED(input->ReleaseBuffer(frames))) return failed;
            if (WaitForSingleObject(process.get(), 0) != WAIT_TIMEOUT) return lost;
            if (!writeAll(buffer.data(), bytes)) return failed;
        }
    }
}

int wmain(int argc, wchar_t** argv) {
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return failed;
    int result = failed;
    if (argc == 2 && wcscmp(argv[1], L"--list") == 0) result = listSessions();
    if (argc == 3) result = capture(wcstoul(argv[1], nullptr, 10), _wcstoui64(argv[2], nullptr, 10));
    CoUninitialize();
    return result;
}

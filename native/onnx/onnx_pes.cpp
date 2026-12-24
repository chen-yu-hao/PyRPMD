/* Optional batched ONNX Runtime PES (host ABI v1 + CUDA device-memory extension).
 * SPDX-License-Identifier: MIT
 * Contract: ../ABI.md. No Python/JAX calls in this library.
 */
#include "pyrpmd/pes_api_v1.h"
#include "pyrpmd/pes_api_cuda_v1.h"
#include "onnx_proto_rewrite.h"
#include "scatter_nd_cuda.h"
#if PYRPMD_ONNX_HAS_CUDA
#include "onnx_cuda.hpp"
#endif
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace {
struct Error : std::runtime_error {
    int32_t code;
    Error(int32_t c, const std::string& s) : std::runtime_error(s), code(c) {}
};
void require(bool ok, const char* text, int32_t code = PYRPMD_INVALID_ARGUMENT_V1) {
    if (!ok) throw Error(code, text);
}
// Diagnostics never allocate or throw; ASCII sanitization also makes truncation
// safe when an external runtime's what() contains multi-byte UTF-8.
template<class Err>
void diagnostic(Err* e, const char* text) noexcept {
    if (!e) return;
    const size_t len = std::strlen(text);
    e->required_capacity = static_cast<int64_t>(len + 1);
    if (!e->message || e->capacity <= 0) return;
    const size_t n = std::min(len, static_cast<size_t>(e->capacity - 1));
    for (size_t i=0; i<n; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        e->message[i] = c < 128 ? static_cast<char>(c) : '?';
    }
    e->message[n] = '\0';
}
template<class Err, class F>
int32_t guarded(Err* e, int32_t fallback, F&& f) noexcept {
    if (e && (e->capacity < 0 || (e->capacity > 0 && !e->message)))
        return PYRPMD_INVALID_ARGUMENT_V1;
    diagnostic(e, "");
    try { f(); return PYRPMD_OK_V1; }
    catch (const Error& x) { diagnostic(e, x.what()); return x.code; }
#if PYRPMD_ONNX_HAS_CUDA
    catch (const pyrpmd_onnx_cuda::CudaError& x) { diagnostic(e, x.what()); return x.code; }
#endif
    catch (const std::bad_alloc&) { diagnostic(e, "allocation failed"); return PYRPMD_INTERNAL_ERROR_V1; }
    catch (const std::exception& x) { diagnostic(e, x.what()); return fallback; }
    catch (...) { diagnostic(e, "unknown native exception"); return PYRPMD_INTERNAL_ERROR_V1; }
}
int64_t integer(const json& j, int64_t low, int64_t high, const char* text) {
    require(j.is_number_integer(), text, PYRPMD_INVALID_CONFIG_V1);
    if (j.is_number_unsigned())
        require(j.get<uint64_t>() <= static_cast<uint64_t>(high), text, PYRPMD_INVALID_CONFIG_V1);
    const int64_t n = j.get<int64_t>();
    require(n >= low && n <= high, text, PYRPMD_INVALID_CONFIG_V1);
    return n;
}
double constant(const json& c, const char* name, double reference) {
    const auto& item = c.at(name);
    require(item.is_number(), "invalid conversion constant", PYRPMD_INVALID_CONFIG_V1);
    const double v = item.get<double>();
    require(std::isfinite(v) && std::abs(v/reference - 1.) < 1.e-6,
            "conversion constant outside supported CODATA range", PYRPMD_INVALID_CONFIG_V1);
    return v;
}
void tensor_contract(const Ort::TypeInfo& type, const std::vector<int64_t>& expected) {
    require(type.GetONNXType() == ONNX_TYPE_TENSOR, "ONNX I/O must be tensors", PYRPMD_INVALID_CONFIG_V1);
    const auto t = type.GetTensorTypeAndShapeInfo();
    require(t.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
            "ONNX positions, energy and forces must all be float64", PYRPMD_INVALID_CONFIG_V1);
    const auto dims = t.GetShape();
    require(dims.size() == expected.size() && dims[0] == -1,
            "ONNX I/O must have a dynamic leading batch dimension", PYRPMD_INVALID_CONFIG_V1);
    for (size_t i=1; i<dims.size(); ++i)
        require(dims[i] == expected[i], "ONNX atom/Cartesian dimensions mismatch", PYRPMD_INVALID_CONFIG_V1);
}
bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    const auto a0 = reinterpret_cast<uintptr_t>(a);
    const auto b0 = reinterpret_cast<uintptr_t>(b);
    return a0 <= b0 ? (b0 - a0) < a_bytes : (a0 - b0) < b_bytes;
}
Ort::Env& shared_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pyrpmd-onnx");
    static std::once_flag telemetry_once;
    std::call_once(telemetry_once, [&] { env.DisableTelemetryEvents(); });
    return env;
}
}

struct pyrpmd_pes_context_v1 {
    Ort::MemoryInfo memory{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
#if PYRPMD_ONNX_HAS_CUDA_KERNELS
    // Declared before session so ORT destroys custom-op kernels before this domain.
    std::unique_ptr<pyrpmd_onnx::ScatterNDCudaRegistration> scatter_nd_cuda;
#endif
#if PYRPMD_ONNX_HAS_CUDA
    // Declared before session so session tears down while ort_stream is alive.
    std::unique_ptr<pyrpmd_onnx_cuda::CudaExecState> cuda;
    Ort::MemoryInfo cuda_memory{nullptr};
    Ort::RunOptions cuda_run_options{nullptr};
#endif
    std::unique_ptr<Ort::Session> session;
#if PYRPMD_ONNX_HAS_CUDA
    std::unique_ptr<Ort::IoBinding> io_binding;
#endif
    std::mutex mutex;
    int64_t natoms = 0, cached_batch = 0;
    double coordinate_factor = 1., energy_factor = 1.;
    std::string metadata, input_name, energy_name, force_name;
    std::vector<double> positions, energy, force;
    Ort::Value input{nullptr};
    std::vector<Ort::Value> outputs;

    explicit pyrpmd_pes_context_v1(const json& config) {
        require(config.is_object(), "config must be a JSON object", PYRPMD_INVALID_CONFIG_V1);
        const std::vector<std::string> allowed = {"model", "device", "intra_op_threads", "allow_cpu_fallback",
            "natoms", "symbols", "atomic_numbers", "charge", "multiplicity"};
        for (const auto& item : config.items())
            require(std::find(allowed.begin(), allowed.end(), item.key()) != allowed.end(),
                    "unknown ONNX configuration key", PYRPMD_INVALID_CONFIG_V1);
        const std::string model = config.at("model").get<std::string>();
        require(!model.empty(), "model path is empty", PYRPMD_INVALID_CONFIG_V1);
        const std::string device = config.value("device", std::string("cpu"));
        const bool cpu_fallback = config.value("allow_cpu_fallback", false);
        const int threads = static_cast<int>(integer(config.value("intra_op_threads", json(1)), 1, 1024,
                                                      "intra_op_threads must be an integer in [1,1024]"));
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const auto providers = Ort::GetAvailableProviders();
        const bool has_cuda_provider =
            std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
        const bool float64_cuda_scatter_nd = (PYRPMD_ONNX_HAS_CUDA_KERNELS != 0) && has_cuda_provider;
#ifdef _WIN32
        const std::filesystem::path model_path = std::filesystem::u8path(model);
#else
        const std::filesystem::path model_path(model);
#endif
        pyrpmd_onnx::ScatterNDRewriteResult cuda_rewrite;
        bool cuda_device_memory_enabled = false;
        if (device != "cpu") {
            require(device.rfind("cuda:", 0) == 0 && device.size() > 5,
                    "device must be cpu or cuda:<nonnegative index>", PYRPMD_INVALID_CONFIG_V1);
            const auto index = device.substr(5);
            require(std::all_of(index.begin(), index.end(), [](char c){ return c >= '0' && c <= '9'; }),
                    "invalid CUDA device index", PYRPMD_INVALID_CONFIG_V1);
            require(index.size() < 10 && (index == "0" || index[0] != '0'),
                    "invalid CUDA device index", PYRPMD_INVALID_CONFIG_V1);
            const int cuda_device_id = std::stoi(index);
            require(has_cuda_provider,
                    "CUDA requested but this ONNX Runtime has no CUDA provider", PYRPMD_BACKEND_FAILURE_V1);
            std::ifstream model_stream(model_path, std::ios::binary | std::ios::ate);
            require(model_stream.is_open(), "cannot open ONNX model file", PYRPMD_INVALID_CONFIG_V1);
            const auto stream_end = model_stream.tellg();
            require(stream_end > 0, "empty or unreadable ONNX model file", PYRPMD_INVALID_CONFIG_V1);
            std::vector<uint8_t> raw_bytes(static_cast<size_t>(stream_end));
            model_stream.seekg(0, std::ios::beg);
            require(static_cast<bool>(model_stream.read(
                        reinterpret_cast<char*>(raw_bytes.data()),
                        static_cast<std::streamsize>(raw_bytes.size()))),
                    "failed to read ONNX model file", PYRPMD_INVALID_CONFIG_V1);
            cuda_rewrite = pyrpmd_onnx::rewrite_float64_scatter_nd_for_cuda(
                raw_bytes.data(), raw_bytes.size(),
                PYRPMD_ONNX_HAS_CUDA_KERNELS != 0,
                pyrpmd_onnx::kScatterNDCudaDomain);
#if PYRPMD_ONNX_HAS_CUDA_KERNELS
            try {
                scatter_nd_cuda = std::make_unique<pyrpmd_onnx::ScatterNDCudaRegistration>(cuda_device_id);
            } catch (const std::exception& ex) {
                throw Error(PYRPMD_BACKEND_FAILURE_V1, ex.what());
            }
            scatter_nd_cuda->Attach(options);
#else
            if (cuda_rewrite.valid_wire && cuda_rewrite.has_float64_scatter_nd && !cpu_fallback) {
                throw Error(PYRPMD_BACKEND_FAILURE_V1,
                            "model uses float64 ScatterND on CUDA; rebuild libpyrpmd_onnx with "
                            "-DPYRPMD_ONNX_CUDA_KERNELS=ON");
            }
#endif
            OrtCUDAProviderOptionsV2* raw = nullptr;
            const auto& api = Ort::GetApi();
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
            const auto release = [&api](OrtCUDAProviderOptionsV2* p){ api.ReleaseCUDAProviderOptions(p); };
            std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(release)> ort_cuda_opts(raw, release);
#if PYRPMD_ONNX_HAS_CUDA
            cuda = std::make_unique<pyrpmd_onnx_cuda::CudaExecState>(cuda_device_id);
            cuda_memory = Ort::MemoryInfo("Cuda", OrtDeviceAllocator, cuda_device_id, OrtMemTypeDefault);
            cuda_run_options = Ort::RunOptions{};
            if (!cpu_fallback) {
                cuda_run_options.AddConfigEntry("disable_synchronize_execution_providers", "1");
            }
            const char* keys[] = {"device_id", "do_copy_in_default_stream"};
            const char* values[] = {index.c_str(), "0"};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(ort_cuda_opts.get(), keys, values, 2));
            Ort::ThrowOnError(api.UpdateCUDAProviderOptionsWithValue(
                ort_cuda_opts.get(), "user_compute_stream", cuda->ort_stream()));
            cuda_device_memory_enabled = true;
#else
            (void)cuda_device_id;
            const char* keys[] = {"device_id"};
            const char* values[] = {index.c_str()};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(ort_cuda_opts.get(), keys, values, 1));
#endif
            options.AppendExecutionProvider_CUDA_V2(*ort_cuda_opts);
            if (!cpu_fallback) options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        }
        if (cuda_rewrite.rewritten) {
            session = std::make_unique<Ort::Session>(
                shared_ort_env(), cuda_rewrite.model_bytes.data(), cuda_rewrite.model_bytes.size(), options);
        } else {
            session = std::make_unique<Ort::Session>(shared_ort_env(), model_path.c_str(), options);
        }
#if PYRPMD_ONNX_HAS_CUDA
        if (cuda) {
            io_binding = std::make_unique<Ort::IoBinding>(*session);
        }
#endif
        Ort::AllocatorWithDefaultOptions allocator;
        const auto model_metadata = session->GetModelMetadata();
        const auto text = model_metadata.LookupCustomMetadataMapAllocated("pyrpmd.onnx", allocator);
        require(text && std::strlen(text.get()) <= 1048576,
                "missing/oversized pyrpmd.onnx model metadata; use export_jaxpip.py", PYRPMD_INVALID_CONFIG_V1);
        const auto spec = json::parse(text.get());
        require(spec.at("schema") == "pyrpmd.onnx/1" && spec.at("batch_independent") == true,
                "model must declare schema pyrpmd.onnx/1 and independent structures", PYRPMD_INVALID_CONFIG_V1);
        const auto atoms = spec.at("atomic_numbers");
        require(atoms.is_array() && !atoms.empty() && atoms.size() <= 1000000,
                "invalid model atomic_numbers", PYRPMD_INVALID_CONFIG_V1);
        for (const auto& z : atoms) integer(z, 1, 118, "invalid atomic number");
        natoms = static_cast<int64_t>(atoms.size());
        const auto state = spec.at("state");
        integer(state.at("charge"), -1000000, 1000000, "invalid charge");
        integer(state.at("multiplicity"), 1, 1000000, "invalid multiplicity");
        if (config.contains("natoms")) require(config.at("natoms") == natoms, "atom count mismatch", PYRPMD_INVALID_CONFIG_V1);
        if (config.contains("atomic_numbers")) require(config.at("atomic_numbers") == atoms, "element ordering mismatch", PYRPMD_INVALID_CONFIG_V1);
        for (const char* key : {"charge", "multiplicity"})
            if (config.contains(key)) require(config.at(key) == state.at(key), "electronic state mismatch", PYRPMD_INVALID_CONFIG_V1);
        const std::string length = spec.at("position_unit"), eunit = spec.at("energy_unit");
        require((length == "angstrom" || length == "bohr") && (eunit == "eV" || eunit == "hartree"),
                "unsupported model units", PYRPMD_INVALID_CONFIG_V1);
        require(spec.at("force_unit") == eunit + "/" + length,
                "forces must be negative Cartesian gradients in energy/length", PYRPMD_INVALID_CONFIG_V1);
        // Constants are copied from the exporting PyRPMD/SciPy environment so
        // that a change of CODATA revision cannot silently change a model.
        if (length == "angstrom") coordinate_factor = constant(spec.at("constants"), "bohr_angstrom", 0.529177210544);
        if (eunit == "eV") energy_factor = constant(spec.at("constants"), "ev_to_hartree", 0.03674932217566422);
        require(session->GetInputCount() == 1 && session->GetOutputCount() == 2,
                "model must have one input and ordered (energy, forces) outputs", PYRPMD_INVALID_CONFIG_V1);
        tensor_contract(session->GetInputTypeInfo(0), {-1, natoms, 3});
        tensor_contract(session->GetOutputTypeInfo(0), {-1});
        tensor_contract(session->GetOutputTypeInfo(1), {-1, natoms, 3});
        input_name = session->GetInputNameAllocated(0, allocator).get();
        energy_name = session->GetOutputNameAllocated(0, allocator).get();
        force_name = session->GetOutputNameAllocated(1, allocator).get();
        metadata = json{{"schema","pyrpmd.pes/1"}, {"abi_version",1},
            {"cuda_abi_version", PYRPMD_PES_CUDA_ABI_VERSION_V1},
            {"provider_name","onnxruntime"}, {"provider_version",Ort::GetVersionString()},
            {"natoms",natoms}, {"atomic_numbers",atoms}, {"state",state},
            {"layout","B,N,3:C"}, {"dtype","float64"}, {"position_unit","bohr"},
            {"energy_unit","hartree"}, {"force_unit","hartree/bohr"},
            {"boundary_conditions","nonperiodic"}, {"execution_device",device},
            {"batch_independent",true}, {"trajectory_batch_safe",true},
            {"thread_safety","context_serial"}, {"model_spec",spec},
            {"capabilities",{{"stateful",false}, {"native_batch",true},
                {"independent_contexts",true}, {"host_memory",true},
                {"cuda_device_memory",cuda_device_memory_enabled},
                {"execution_device",device},
                {"allow_cpu_fallback",cpu_fallback},
                {"float64_cuda_scatter_nd",float64_cuda_scatter_nd}}}}.dump();
    }
    void buffers(int64_t b, size_t n) {
        if (cached_batch == b) return;
        cached_batch = 0;
        outputs.clear();
        input = Ort::Value(nullptr);
        positions.resize(n); energy.resize(static_cast<size_t>(b)); force.resize(n);
        const std::array<int64_t,3> shape{b,natoms,3};
        const std::array<int64_t,1> eshape{b};
        input = Ort::Value::CreateTensor<double>(memory, positions.data(), n, shape.data(), shape.size());
        outputs.push_back(Ort::Value::CreateTensor<double>(memory, energy.data(), energy.size(), eshape.data(), 1));
        outputs.push_back(Ort::Value::CreateTensor<double>(memory, force.data(), n, shape.data(), shape.size()));
        cached_batch = b;
    }
};

extern "C" {
int32_t pyrpmd_pes_abi_version_v1(void) { return PYRPMD_PES_ABI_VERSION_V1; }
int32_t pyrpmd_pes_cuda_abi_version_v1(void) { return PYRPMD_PES_CUDA_ABI_VERSION_V1; }
int32_t pyrpmd_pes_create_v1(const pyrpmd_create_options_v1* o, pyrpmd_pes_context_v1** out, pyrpmd_error_v1* e) {
    if (out) *out = nullptr;
    return guarded(e, PYRPMD_INVALID_CONFIG_V1, [&]{
        require(o && out, "null create argument");
        require(o->abi_version == 1 && o->struct_size == sizeof(*o), "create ABI mismatch", PYRPMD_ABI_MISMATCH_V1);
        require(o->config_json && o->config_json_bytes > 0 && o->config_json_bytes <= 1048576, "invalid config buffer");
        const auto cfg = json::parse(o->config_json, o->config_json + o->config_json_bytes);
        auto ctx = std::make_unique<pyrpmd_pes_context_v1>(cfg);
        *out = ctx.release();
    });
}
int32_t pyrpmd_pes_metadata_v1(const pyrpmd_pes_context_v1* c, char* buf, int64_t cap,
                              int64_t* required, pyrpmd_error_v1* e) {
    return guarded(e, PYRPMD_INTERNAL_ERROR_V1, [&]{
        require(c && required && cap >= 0 && (cap == 0 || buf), "invalid metadata buffer");
        *required = static_cast<int64_t>(c->metadata.size() + 1);
        if (cap < *required) {
            if (cap > 0) buf[0] = '\0';
            throw Error(PYRPMD_BUFFER_TOO_SMALL_V1, "metadata buffer too small");
        }
        std::memcpy(buf, c->metadata.c_str(), static_cast<size_t>(*required));
    });
}
int32_t pyrpmd_pes_evaluate_v1(pyrpmd_pes_context_v1* c, const pyrpmd_pes_input_v1* in,
                              pyrpmd_pes_output_v1* out, pyrpmd_error_v1* e) {
    return guarded(e, PYRPMD_BACKEND_FAILURE_V1, [&]{
        require(c && in && out, "null evaluate argument");
        require(in->abi_version == 1 && out->abi_version == 1 && in->struct_size == sizeof(*in)
                && out->struct_size == sizeof(*out), "evaluate ABI mismatch", PYRPMD_ABI_MISMATCH_V1);
        require(in->layout == 1 && in->scalar_type == 1, "expected contiguous float64 B,N,3");
        const int64_t b = in->nstructures, n = in->natoms;
        require(b > 0 && n == c->natoms && n <= INT64_MAX/3 && b <= INT64_MAX/(3*n), "invalid/overflowing batch shape");
        const int64_t count = b*n*3;
        require(static_cast<uint64_t>(count) <= std::numeric_limits<size_t>::max()/sizeof(double), "batch byte size overflow");
        require(in->positions && out->energies && out->forces && out->structure_status, "null tensor buffer");
        require(in->positions_count == count && out->forces_count == count && out->energies_count == b
                && out->structure_status_count == b, "tensor buffer count mismatch");
        if (out->structure_messages) {
            require(out->structure_message_stride > 0 && b <= INT64_MAX/out->structure_message_stride
                    && out->structure_messages_capacity >= b*out->structure_message_stride, "invalid frame message buffer");
        } else require(out->structure_message_stride == 0 && out->structure_messages_capacity == 0, "invalid omitted message buffer");
        const size_t pos_bytes = static_cast<size_t>(count) * sizeof(double);
        const size_t ene_bytes = static_cast<size_t>(b) * sizeof(double);
        const size_t sta_bytes = static_cast<size_t>(b) * sizeof(pyrpmd_structure_status_v1);
        const size_t msg_bytes = out->structure_messages
            ? static_cast<size_t>(b * out->structure_message_stride) : 0;
        require(!ranges_overlap(in->positions, pos_bytes, out->energies, ene_bytes)
                && !ranges_overlap(in->positions, pos_bytes, out->forces, pos_bytes)
                && !ranges_overlap(in->positions, pos_bytes, out->structure_status, sta_bytes)
                && !ranges_overlap(in->positions, pos_bytes, out->structure_messages, msg_bytes)
                && !ranges_overlap(out->energies, ene_bytes, out->forces, pos_bytes)
                && !ranges_overlap(out->energies, ene_bytes, out->structure_status, sta_bytes)
                && !ranges_overlap(out->energies, ene_bytes, out->structure_messages, msg_bytes)
                && !ranges_overlap(out->forces, pos_bytes, out->structure_status, sta_bytes)
                && !ranges_overlap(out->forces, pos_bytes, out->structure_messages, msg_bytes)
                && !ranges_overlap(out->structure_status, sta_bytes, out->structure_messages, msg_bytes),
                "host input and output tensor buffers must not overlap");

        std::lock_guard<std::mutex> lock(c->mutex);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::fill_n(out->energies, b, nan);
        std::fill_n(out->forces, count, nan);
        std::fill_n(out->structure_status, b, PYRPMD_STRUCTURE_FAILED_V1);
        for (int64_t k=0; k<b; ++k)
            if (out->structure_messages) out->structure_messages[k*out->structure_message_stride] = '\0';
        c->buffers(b, static_cast<size_t>(count));
        std::vector<uint8_t> frame_input_ok(static_cast<size_t>(b), 1);
        bool any_valid = false;
        const int64_t dof = 3 * n;
        for (int64_t k=0; k<b; ++k) {
            const auto offset = static_cast<size_t>(k * dof);
            bool ok = true;
            for (int64_t j=0; j<dof; ++j) {
                const double raw_x = in->positions[offset + static_cast<size_t>(j)];
                const double scaled_x = raw_x * c->coordinate_factor;
                if (!std::isfinite(raw_x) || !std::isfinite(scaled_x)) ok = false;
                c->positions[offset + static_cast<size_t>(j)] = ok ? scaled_x : 0.0;
            }
            if (!ok) {
                frame_input_ok[static_cast<size_t>(k)] = 0;
                std::fill_n(c->positions.data() + offset, static_cast<size_t>(dof), 0.0);
            } else {
                any_valid = true;
            }
        }
        if (any_valid) {
            const char* input_names[] = {c->input_name.c_str()};
            const char* output_names[] = {c->energy_name.c_str(), c->force_name.c_str()};
            // Synchronous host evaluation with preallocated host outputs.
#if PYRPMD_ONNX_HAS_CUDA
            if (c->cuda) c->cuda->sync_pending_finalize();
#endif
#if PYRPMD_ONNX_HAS_CUDA_KERNELS
            if (c->scatter_nd_cuda) c->scatter_nd_cuda->ResetOutOfBoundsFlag();
#endif
            c->session->Run(Ort::RunOptions{nullptr}, input_names, &c->input, 1, output_names, c->outputs.data(), 2);
#if PYRPMD_ONNX_HAS_CUDA
            if (c->cuda) c->cuda->sync_ort_stream();
#endif
#if PYRPMD_ONNX_HAS_CUDA_KERNELS
            if (c->scatter_nd_cuda && c->scatter_nd_cuda->ConsumeOutOfBoundsFlag())
                throw Error(PYRPMD_BACKEND_FAILURE_V1, "CUDA ScatterND index out of bounds");
#endif
        }
        const double ff = c->energy_factor * c->coordinate_factor;
        for (int64_t k=0; k<b; ++k) {
            if (!frame_input_ok[static_cast<size_t>(k)]) {
                out->structure_status[k] = PYRPMD_STRUCTURE_NONFINITE_V1;
                if (out->structure_messages) {
                    pyrpmd_error_v1 msg{out->structure_messages+k*out->structure_message_stride, out->structure_message_stride, 0};
                    diagnostic(&msg, "nonfinite input coordinate");
                }
                continue;
            }
            const auto offset = static_cast<size_t>(k*dof);
            const double energy = c->energy[static_cast<size_t>(k)] * c->energy_factor;
            bool good = std::isfinite(energy);
            for (int64_t j=0; j<dof; ++j) good = good && std::isfinite(c->force[offset+static_cast<size_t>(j)] * ff);
            if (!good) {
                out->structure_status[k] = PYRPMD_STRUCTURE_NONFINITE_V1;
                if (out->structure_messages) {
                    pyrpmd_error_v1 msg{out->structure_messages+k*out->structure_message_stride, out->structure_message_stride, 0};
                    diagnostic(&msg, "nonfinite ONNX energy/force");
                }
                continue;
            }
            out->energies[k] = energy;
            for (int64_t j=0; j<dof; ++j) out->forces[offset+static_cast<size_t>(j)] = c->force[offset+static_cast<size_t>(j)] * ff;
            out->structure_status[k] = PYRPMD_STRUCTURE_OK_V1;
        }
    });
}
int32_t pyrpmd_pes_evaluate_cuda_v1(void* raw_ctx, const pyrpmd_pes_cuda_input_v1* in,
                                    pyrpmd_pes_cuda_output_v1* out, pyrpmd_cuda_error_v1* e) {
    return guarded(e, PYRPMD_CUDA_BACKEND_FAILURE_V1, [&]{
        auto* c = static_cast<pyrpmd_pes_context_v1*>(raw_ctx);
        require(c && in && out, "null CUDA evaluate argument", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require(in->cuda_abi_version == PYRPMD_PES_CUDA_ABI_VERSION_V1
                && out->cuda_abi_version == PYRPMD_PES_CUDA_ABI_VERSION_V1
                && in->struct_size == static_cast<int32_t>(sizeof(*in))
                && out->struct_size == static_cast<int32_t>(sizeof(*out)),
                "CUDA evaluate ABI mismatch", PYRPMD_CUDA_ABI_MISMATCH_V1);
        require(in->layout == PYRPMD_LAYOUT_BNC_CUDA_V1
                && in->scalar_type == PYRPMD_SCALAR_FLOAT64_CUDA_V1
                && in->flags == 0,
                "expected contiguous float64 B,N,3 with flags=0", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
#if !PYRPMD_ONNX_HAS_CUDA
        throw Error(PYRPMD_CUDA_INVALID_CONFIG_V1,
                    "libpyrpmd_onnx was built without CUDA Toolkit device-memory support");
#else
        require(c->cuda && c->io_binding,
                "ONNX context is not configured on a CUDA device; set device='cuda:<index>'",
                PYRPMD_CUDA_INVALID_CONFIG_V1);
        require(in->device_id == c->cuda->device_id(),
                "CUDA input device_id does not match context execution_device",
                PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        const int64_t b = in->nstructures, n = in->natoms;
        require(b > 0 && n == c->natoms && n <= INT64_MAX/3 && b <= INT64_MAX/(3*n),
                "invalid/overflowing CUDA batch shape", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        const int64_t count = b*n*3;
        require(static_cast<uint64_t>(count) <= std::numeric_limits<size_t>::max()/sizeof(double),
                "CUDA batch byte size overflow", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require(!in->d_cells && in->cells_count == 0 && !in->d_pbc && in->pbc_count == 0,
                "nonperiodic ONNX provider does not accept cells/PBC",
                PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require(!out->d_virials && out->virials_count == 0,
                "nonperiodic ONNX provider does not supply virials",
                PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require(in->d_positions && out->d_energies && out->d_forces,
                "null CUDA tensor device pointer", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require(in->positions_count == count && out->forces_count == count && out->energies_count == b,
                "CUDA tensor buffer count mismatch", PYRPMD_CUDA_INVALID_ARGUMENT_V1);
        require((out->d_structure_status && out->structure_status_count == b)
                || (!out->d_structure_status && out->structure_status_count == 0),
                "invalid CUDA structure_status buffer count", PYRPMD_CUDA_INVALID_ARGUMENT_V1);

        std::lock_guard<std::mutex> lock(c->mutex);
        const double* d_ort_input = c->cuda->prepare_input_and_wait_ort(
            in->cuda_stream, in->d_positions, out->d_energies, out->d_forces,
            out->d_structure_status, b, count, c->coordinate_factor);

        const std::array<int64_t, 3> q_shape{b, n, 3};
        const std::array<int64_t, 1> e_shape{b};
        Ort::Value in_tensor = Ort::Value::CreateTensor<double>(
            c->cuda_memory, const_cast<double*>(d_ort_input), static_cast<size_t>(count),
            q_shape.data(), q_shape.size());
        Ort::Value e_tensor = Ort::Value::CreateTensor<double>(
            c->cuda_memory, out->d_energies, static_cast<size_t>(b),
            e_shape.data(), e_shape.size());
        Ort::Value f_tensor = Ort::Value::CreateTensor<double>(
            c->cuda_memory, out->d_forces, static_cast<size_t>(count),
            q_shape.data(), q_shape.size());

        struct ClearGuard {
            Ort::IoBinding* b;
            ~ClearGuard() noexcept {
                if (b) {
                    try {
                        b->ClearBoundInputs();
                        b->ClearBoundOutputs();
                    } catch (...) {
                    }
                }
            }
        } clear_guard{c->io_binding.get()};

        c->io_binding->ClearBoundInputs();
        c->io_binding->ClearBoundOutputs();
        c->io_binding->BindInput(c->input_name.c_str(), in_tensor);
        c->io_binding->BindOutput(c->energy_name.c_str(), e_tensor);
        c->io_binding->BindOutput(c->force_name.c_str(), f_tensor);
        const volatile int32_t* d_oob_flag = nullptr;
#if PYRPMD_ONNX_HAS_CUDA_KERNELS
        if (c->scatter_nd_cuda) {
            c->scatter_nd_cuda->ResetOutOfBoundsFlagAsync(c->cuda->ort_stream());
            d_oob_flag = c->scatter_nd_cuda->DeviceOutOfBoundsFlag();
        }
#endif
        c->session->Run(c->cuda_run_options, *c->io_binding);

        c->cuda->finalize_outputs_on_caller_stream(
            in->cuda_stream, in->d_positions, out->d_energies, out->d_forces,
            out->d_structure_status, b, n, c->coordinate_factor, c->energy_factor, d_oob_flag);
#endif
    });
}
void pyrpmd_pes_destroy_v1(pyrpmd_pes_context_v1* c) { delete c; }
}

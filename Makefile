NVCC   := nvcc
CC     ?= cc
CC_LAUNCHER ?=
CUDA_HOME ?= /usr/local/cuda
PREFIX ?= /usr/local
DESTDIR ?=
TKM_VERSION := $(shell sed -n 's/^#define TKM_VERSION_STR[[:space:]]*"\([^"]*\)".*/\1/p' include/tkm.h)
ARCH   ?= -arch=sm_86
NVCC_FLAGS ?=
SANITIZE ?= 0
ifeq ($(SANITIZE),1)
HOST_SANITIZE_FLAGS := -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
CFLAGS := -O1 -g -Iinclude -I$(CUDA_HOME)/include $(HOST_SANITIZE_FLAGS)
NVCC_CFLAGS := -O1 -g -Iinclude -I$(CUDA_HOME)/include
NVCC_HOST_FLAGS := -Xcompiler "-fPIC $(HOST_SANITIZE_FLAGS)"
NVCC_LINK_FLAGS := -Xcompiler "$(HOST_SANITIZE_FLAGS)"
else
CFLAGS := -O3 -Iinclude -I$(CUDA_HOME)/include
NVCC_CFLAGS := $(CFLAGS)
NVCC_HOST_FLAGS := -Xcompiler -fPIC
NVCC_LINK_FLAGS :=
endif
LDFLAGS := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -lnvrtc -lcuda -lcublas -lcublasLt -lm -lpthread

LIB_C_SRCS := src/tkm_formula.c \
              src/tkm_registry.c \
              src/tkm_core.c \
              src/tkm_codegen.c \
              src/tkm_safetensors.c \
              src/tkm_gguf.c

LIB_CU_SRCS := src/tkm_nvrtc.cu \
               src/tkm_quant_moe_kernels.cu \
               src/tkm_flash_attn_fwd.cu \
               src/tkm_flash_attn_bwd_dq.cu \
               src/tkm_flash_attn_bwd_dkv.cu \
               src/tkm_kv_kernels.cu \
               src/tkm_gdn_chunk.cu \
               src/tkm_audio_gpu.cu \
               src/tkm_gpu.cu \
               src/tkm_kv_infer.cu \
               src/tkm_paged_kv.cu \
               src/tkm_diffusion.cu \
               src/tkm_lora_moe_audit.cu \
               src/tkm_multigpu.cu

LIB_C_HDRS := include/tkm.h \
              src/tkm_formula.h \
              src/tkm_jit_attention.h

LIB_CU_HDRS := $(LIB_C_HDRS) \
               src/tkm_gpu_internal.cuh \
               src/tkm_cuda_dispatch.cuh \
               src/tkm_fa2_mma.cuh \
               src/tkm_sampling_helpers.cuh \
               src/tkm_v11_kernels.cuh \
               src/tkm_v12_kernels.cuh

LIB_OBJS := $(patsubst src/%.c,build/%.c.o,$(LIB_C_SRCS)) \
            $(patsubst src/%.cu,build/%.cu.o,$(LIB_CU_SRCS))

EXTRA_OBJS := build/tkm_tokenizer.c.o \
              build/tkm_grammar.c.o \
              build/tkm_image.c.o \
              build/tkm_audio.c.o

AUDIT_C_OBJS := build/tests/tkm_cpu_ref.c.o \
                build/tests/tkm_audit_math.c.o \
                build/tests/tkm_audit_grammar.c.o \
                build/tests/tkm_audit_image.c.o \
                build/tests/tkm_audit_audio.c.o \
                build/tests/tkm_audit_security.c.o \
                build/tests/audit_main.c.o

AUDIT_HDRS := include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h \
              examples/hf_common.h examples/hf_diffusion_common.h src/tkm_studio.h tests/tkm_audit.h tests/tkm_cpu_ref.h tests/tkm_coord_ref.h tests/audit_cases.def tests/audit_parts.def tests/audit_report.h tests/audit_workspace.h

all: tkm libtkm.so libtkm.a tkm_audit

build/%.c.o: src/%.c $(LIB_C_HDRS)
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/tkm_tokenizer.c.o: src/tkm_tokenizer.c include/tkm.h include/tkm_tokenizer.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/tkm_grammar.c.o: src/tkm_grammar.c include/tkm.h include/tkm_grammar.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/tkm_image.c.o: src/tkm_image.c include/tkm.h include/tkm_image.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/tkm_audio.c.o: src/tkm_audio.c include/tkm.h include/tkm_audio.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/tkm_studio.c.o: src/tkm_studio.c $(LIB_C_HDRS) src/tkm_studio.h src/tkm_studio_ui.h src/tkm_measure.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/main.c.o: src/main.c include/tkm.h src/tkm_studio.h src/tkm_measure.h
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -fPIC -c $< -o $@

build/%.cu.o: src/%.cu $(LIB_CU_HDRS)
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(NVCC) $(NVCC_CFLAGS) $(NVCC_FLAGS) $(NVCC_HOST_FLAGS) $(ARCH) -c $< -o $@

build/tests/%.c.o: tests/%.c $(AUDIT_HDRS)
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(CC) $(CFLAGS) -Itests -fPIC -c $< -o $@

build/tests/%.cu.o: tests/%.cu $(AUDIT_HDRS) src/tkm_cuda_dispatch.cuh src/tkm_sampling_helpers.cuh
	@mkdir -p $(dir $@)
	$(CC_LAUNCHER) $(NVCC) $(NVCC_CFLAGS) $(NVCC_FLAGS) -Itests $(NVCC_HOST_FLAGS) $(ARCH) -c $< -o $@

AUDIT_CU_OBJS := build/tests/tkm_audit_engine.cu.o \
                 build/tests/tkm_audit_guards.cu.o

libtkm.a: $(LIB_OBJS)
	$(NVCC) $(ARCH) --lib $(LIB_OBJS) -o libtkm.a

libtkm.so: $(LIB_OBJS)
	$(NVCC) $(NVCC_CFLAGS) $(NVCC_HOST_FLAGS) -shared $(ARCH) $(LIB_OBJS) $(NVCC_LINK_FLAGS) $(LDFLAGS) -o libtkm.so

tkm: build/main.c.o build/tkm_studio.c.o libtkm.a
	$(NVCC) $(NVCC_CFLAGS) $(ARCH) build/main.c.o build/tkm_studio.c.o libtkm.a $(NVCC_LINK_FLAGS) $(LDFLAGS) -o tkm

tkm_audit: libtkm.a $(EXTRA_OBJS) build/tkm_studio.c.o $(AUDIT_C_OBJS) $(AUDIT_CU_OBJS)
	$(NVCC) $(NVCC_CFLAGS) $(ARCH) $(EXTRA_OBJS) build/tkm_studio.c.o $(AUDIT_C_OBJS) $(AUDIT_CU_OBJS) libtkm.a $(NVCC_LINK_FLAGS) $(LDFLAGS) -o tkm_audit

mnist_idx: examples/mnist_idx.c include/tkm.h libtkm.so
	$(CC) -O2 -Iinclude examples/mnist_idx.c -L. -ltkm -Wl,-rpath,'$$ORIGIN' -o mnist_idx

mnist_idx_static: examples/mnist_idx.c include/tkm.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/mnist_idx.c libtkm.a $(LDFLAGS) -o mnist_idx_static

cifar10_bin: examples/cifar10_bin.c include/tkm.h libtkm.so
	$(CC) -O2 -Iinclude examples/cifar10_bin.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o cifar10_bin

cifar10_bin_static: examples/cifar10_bin.c include/tkm.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/cifar10_bin.c libtkm.a $(LDFLAGS) -o cifar10_bin_static

hf_llm_chat: examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_llm_chat

hf_llm_chat_static: examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o libtkm.a $(LDFLAGS) -o hf_llm_chat_static

tkm_serve: examples/tkm_serve.c examples/hf_common.h examples/hf_vlm_common.h examples/hf_whisper_common.h examples/hf_diffusion_common.h $(EXTRA_OBJS) include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h libtkm.so
	$(CC) -O2 -Iinclude examples/tkm_serve.c $(EXTRA_OBJS) -L. -ltkm -lpthread -lm -Wl,-rpath,'$$ORIGIN' -o tkm_serve

tkm_serve_static: examples/tkm_serve.c examples/hf_common.h examples/hf_vlm_common.h examples/hf_whisper_common.h examples/hf_diffusion_common.h $(EXTRA_OBJS) include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tkm_serve.c $(EXTRA_OBJS) libtkm.a -Xcompiler -pthread $(LDFLAGS) -o tkm_serve_static

hf_vlm_chat: examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_vlm_chat

hf_vlm_chat_static: examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o libtkm.a $(LDFLAGS) -o hf_vlm_chat_static

hf_whisper_asr: examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_audio.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_whisper_asr

hf_whisper_asr_static: examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_audio.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o libtkm.a $(LDFLAGS) -o hf_whisper_asr_static

align_finetune: examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o align_finetune

align_finetune_static: examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o libtkm.a $(LDFLAGS) -o align_finetune_static

tiny_llm_train: examples/tiny_llm_train.c build/tkm_tokenizer.c.o include/tkm.h include/tkm_tokenizer.h libtkm.so
	$(CC) -O2 -Iinclude examples/tiny_llm_train.c build/tkm_tokenizer.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o tiny_llm_train

tiny_llm_train_static: examples/tiny_llm_train.c build/tkm_tokenizer.c.o include/tkm.h include/tkm_tokenizer.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tiny_llm_train.c build/tkm_tokenizer.c.o libtkm.a $(LDFLAGS) -o tiny_llm_train_static

qlora_finetune: examples/qlora_finetune.c build/tkm_tokenizer.c.o include/tkm.h include/tkm_tokenizer.h libtkm.so
	$(CC) -O2 -Iinclude examples/qlora_finetune.c build/tkm_tokenizer.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o qlora_finetune

qlora_finetune_static: examples/qlora_finetune.c build/tkm_tokenizer.c.o include/tkm.h include/tkm_tokenizer.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/qlora_finetune.c build/tkm_tokenizer.c.o libtkm.a $(LDFLAGS) -o qlora_finetune_static

tiny_diffusion_train: examples/tiny_diffusion_train.c build/tkm_image.c.o include/tkm.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/tiny_diffusion_train.c build/tkm_image.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o tiny_diffusion_train

tiny_diffusion_train_static: examples/tiny_diffusion_train.c build/tkm_image.c.o include/tkm.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tiny_diffusion_train.c build/tkm_image.c.o libtkm.a $(LDFLAGS) -o tiny_diffusion_train_static

hf_diffusion: examples/hf_diffusion.c examples/hf_common.h examples/hf_diffusion_common.h build/tkm_tokenizer.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_diffusion.c build/tkm_tokenizer.c.o build/tkm_image.c.o -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_diffusion

hf_diffusion_static: examples/hf_diffusion.c examples/hf_common.h examples/hf_diffusion_common.h build/tkm_tokenizer.c.o build/tkm_image.c.o include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_diffusion.c build/tkm_tokenizer.c.o build/tkm_image.c.o libtkm.a $(LDFLAGS) -o hf_diffusion_static

sdk_minimal: examples/sdk_minimal.c include/tkm.h libtkm.so
	$(CC) -O2 -Iinclude examples/sdk_minimal.c -L. -ltkm -Wl,-rpath,'$$ORIGIN' -o sdk_minimal

sdk_minimal_static: examples/sdk_minimal.c include/tkm.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/sdk_minimal.c libtkm.a $(LDFLAGS) -o sdk_minimal_static

DIST_SDK_LDFLAGS := -L dist-sdk/lib -lcudart -lnvrtc -lcuda -lcublas -lcublasLt -ldl -lpthread -lm -lstdc++ -Wl,-rpath,'$$ORIGIN/lib'
DIST_SDK_BINS := dist-sdk/mnist_idx_static_sdk dist-sdk/cifar10_bin_static_sdk dist-sdk/hf_llm_chat_static_sdk \
                 dist-sdk/hf_vlm_chat_static_sdk dist-sdk/hf_whisper_asr_static_sdk dist-sdk/tkm_serve_static_sdk \
                 dist-sdk/tiny_llm_train_static_sdk dist-sdk/qlora_finetune_static_sdk dist-sdk/align_finetune_static_sdk \
                 dist-sdk/tiny_diffusion_train_static_sdk dist-sdk/hf_diffusion_static_sdk dist-sdk/sdk_minimal_static_sdk

dist-sdk/lib/libtkm.a: libtkm.a
	@mkdir -p dist-sdk/include dist-sdk/lib
	cp include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h dist-sdk/include/
	cp libtkm.a dist-sdk/lib/
	cp -a $(CUDA_HOME)/lib64/libcudart.so* $(CUDA_HOME)/lib64/libnvrtc*.so* $(CUDA_HOME)/lib64/libcublas*.so* dist-sdk/lib/
	cp -L $(CUDA_HOME)/lib64/stubs/libcuda.so dist-sdk/lib/

dist-sdk/mnist_idx_static_sdk: examples/mnist_idx.c dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/mnist_idx.c dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/cifar10_bin_static_sdk: examples/cifar10_bin.c dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/cifar10_bin.c dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/hf_llm_chat_static_sdk: examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/hf_llm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/hf_vlm_chat_static_sdk: examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/hf_vlm_chat.c build/tkm_tokenizer.c.o build/tkm_grammar.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/hf_whisper_asr_static_sdk: examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/hf_whisper_asr.c build/tkm_tokenizer.c.o build/tkm_audio.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/tkm_serve_static_sdk: examples/tkm_serve.c $(EXTRA_OBJS) dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/tkm_serve.c $(EXTRA_OBJS) dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/tiny_llm_train_static_sdk: examples/tiny_llm_train.c build/tkm_tokenizer.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/tiny_llm_train.c build/tkm_tokenizer.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/qlora_finetune_static_sdk: examples/qlora_finetune.c build/tkm_tokenizer.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/qlora_finetune.c build/tkm_tokenizer.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/align_finetune_static_sdk: examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/align_finetune.c build/tkm_tokenizer.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/tiny_diffusion_train_static_sdk: examples/tiny_diffusion_train.c build/tkm_image.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/tiny_diffusion_train.c build/tkm_image.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/hf_diffusion_static_sdk: examples/hf_diffusion.c build/tkm_tokenizer.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/hf_diffusion.c build/tkm_tokenizer.c.o build/tkm_image.c.o dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@
dist-sdk/sdk_minimal_static_sdk: examples/sdk_minimal.c dist-sdk/lib/libtkm.a
	$(CC) -O2 -I dist-sdk/include examples/sdk_minimal.c dist-sdk/lib/libtkm.a $(DIST_SDK_LDFLAGS) -o $@

dist-sdk-check: $(DIST_SDK_BINS)

install: tkm libtkm.so libtkm.a
	@install -d "$(DESTDIR)$(PREFIX)/bin" \
	            "$(DESTDIR)$(PREFIX)/lib" \
	            "$(DESTDIR)$(PREFIX)/include" \
	            "$(DESTDIR)$(PREFIX)/lib/pkgconfig" \
	            "$(DESTDIR)$(PREFIX)/lib/cmake/Tokamak"
	install -m 755 tkm "$(DESTDIR)$(PREFIX)/bin/tkm"
	install -m 755 libtkm.so "$(DESTDIR)$(PREFIX)/lib/libtkm.so"
	install -m 644 libtkm.a "$(DESTDIR)$(PREFIX)/lib/libtkm.a"
	install -m 644 include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h "$(DESTDIR)$(PREFIX)/include/"
	sed -e "s|@PREFIX@|$(PREFIX)|g" \
	    -e "s|@VERSION@|$(TKM_VERSION)|g" \
	    -e "s|@CUDA_HOME@|$(CUDA_HOME)|g" \
	    packaging/tokamak.pc.in > "$(DESTDIR)$(PREFIX)/lib/pkgconfig/tokamak.pc"
	chmod 644 "$(DESTDIR)$(PREFIX)/lib/pkgconfig/tokamak.pc"
	install -m 644 packaging/TokamakConfig.cmake "$(DESTDIR)$(PREFIX)/lib/cmake/Tokamak/TokamakConfig.cmake"
	@echo "[Tokamak] Installed v$(TKM_VERSION) to $(DESTDIR)$(PREFIX)"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/tkm" \
	      "$(DESTDIR)$(PREFIX)/lib/libtkm.so" \
	      "$(DESTDIR)$(PREFIX)/lib/libtkm.a" \
	      "$(DESTDIR)$(PREFIX)/include/tkm.h" "$(DESTDIR)$(PREFIX)/include/tkm_tokenizer.h" \
	      "$(DESTDIR)$(PREFIX)/include/tkm_grammar.h" "$(DESTDIR)$(PREFIX)/include/tkm_image.h" \
	      "$(DESTDIR)$(PREFIX)/include/tkm_audio.h" \
	      "$(DESTDIR)$(PREFIX)/lib/pkgconfig/tokamak.pc" \
	      "$(DESTDIR)$(PREFIX)/lib/cmake/Tokamak/TokamakConfig.cmake"
	@rmdir "$(DESTDIR)$(PREFIX)/lib/cmake/Tokamak" 2>/dev/null || true
	@echo "[Tokamak] Uninstalled from $(DESTDIR)$(PREFIX)"

gate: tkm tkm_audit
	sh scripts/check_spills.sh $(if $(filter 1,$(MULTI_SM)),,--lint-only)
	./tkm verify-registry
	@if [ -n "$$TKM_GATE_REPORT" ]; then \
		./tkm_audit --require-gpu --verbose --json "$$TKM_GATE_REPORT"; \
	else ./tkm_audit --require-gpu; fi
	@if command -v compute-sanitizer >/dev/null 2>&1; then \
		extra=""; if [ -n "$$TKM_GATE_REPORT" ]; then extra="--require-gpu --fail-on-skip --verbose"; fi; \
		for tool in memcheck initcheck synccheck racecheck; do \
			echo "[Gate] compute-sanitizer --tool $$tool --error-exitcode 1 ./tkm_audit --sanitizer-fast $$extra"; \
			compute-sanitizer --tool $$tool --error-exitcode 1 ./tkm_audit --sanitizer-fast $$extra || exit 1; \
		done; \
		echo "[Gate PASS] All 4 compute-sanitizer tools passed with 0 errors."; \
	elif [ -n "$$TKM_GATE_REPORT" ]; then \
		echo "[Gate FAIL] compute-sanitizer is required for a hardware report"; exit 1; \
	fi

clean:
	rm -rf build dist-sdk .tkm_cache tkm tkm_audit mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static hf_diffusion hf_diffusion_static tiny_diffusion_train tiny_diffusion_train_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static sdk_minimal sdk_minimal_static *.so *.a *.cu.out *.ptx

.PHONY: all clean gate install uninstall dist-sdk-check tkm_audit mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static hf_diffusion hf_diffusion_static tiny_diffusion_train tiny_diffusion_train_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static sdk_minimal sdk_minimal_static

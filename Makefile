NVCC   := nvcc
ARCH   ?= -arch=sm_86
CFLAGS := -O3 -Iinclude
LDFLAGS := -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs -lnvrtc -lcuda -lcublas -lcublasLt -lm

LIB_C_SRCS := src/tkm_formula.c \
              src/tkm_registry.c \
        src/tkm_core.c \
        src/tkm_codegen.c \
        src/tkm_safetensors.c \
        src/tkm_gguf.c

LIB_CU_SRCS := src/tkm_nvrtc.cu \
        src/tkm_quant_moe_kernels.cu \
        src/tkm_gpu.cu \
        src/tkm_kv_infer.cu \
        src/tkm_paged_kv.cu \
        src/tkm_diffusion.cu \
        src/tkm_lora_moe_audit.cu \
        src/tkm_multigpu.cu

LIB_HDRS := include/tkm.h \
        src/tkm_gpu_internal.cuh \
        src/tkm_sampling_helpers.cuh \
        src/tkm_v11_kernels.cuh \
        src/tkm_v12_kernels.cuh

LIB_OBJS := $(patsubst src/%.c,build/%.c.o,$(LIB_C_SRCS)) \
        $(patsubst src/%.cu,build/%.cu.o,$(LIB_CU_SRCS))

all: tkm libtkm.so libtkm.a tkm_audit

build/%.c.o: src/%.c $(LIB_HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(CFLAGS) -Xcompiler -fPIC $(ARCH) -c $< -o $@

build/%.cu.o: src/%.cu $(LIB_HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(CFLAGS) -Xcompiler -fPIC $(ARCH) -c $< -o $@

libtkm.a: $(LIB_OBJS)
	$(NVCC) $(ARCH) --lib $(LIB_OBJS) -o libtkm.a

libtkm.so: $(LIB_OBJS)
	$(NVCC) $(CFLAGS) -Xcompiler -fPIC -shared $(ARCH) $(LIB_OBJS) $(LDFLAGS) -o libtkm.so

tkm: src/main.c src/tkm_studio.c src/tkm_studio.h src/tkm_studio_ui.h libtkm.a include/tkm.h
	$(NVCC) $(CFLAGS) $(ARCH) src/main.c src/tkm_studio.c libtkm.a $(LDFLAGS) -o tkm

tkm_audit: libtkm.a src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c src/tkm_studio.c src/tkm_studio.h src/tkm_studio_ui.h tests/tkm_cpu_ref.c tests/tkm_audit_engine.cu tests/tkm_audit_math.c tests/tkm_audit_grammar.c tests/tkm_audit_image.c tests/tkm_audit_audio.c tests/audit_main.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h examples/hf_common.h examples/hf_diffusion_common.h tests/tkm_audit.h tests/tkm_cpu_ref.h
	$(NVCC) $(CFLAGS) -Itests $(ARCH) src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c src/tkm_studio.c tests/tkm_cpu_ref.c tests/tkm_audit_engine.cu tests/tkm_audit_math.c tests/tkm_audit_grammar.c tests/tkm_audit_image.c tests/tkm_audit_audio.c tests/audit_main.c libtkm.a $(LDFLAGS) -o tkm_audit

mnist_idx: examples/mnist_idx.c include/tkm.h libtkm.so
	$(CC) -O2 -Iinclude examples/mnist_idx.c -L. -ltkm -Wl,-rpath,'$$ORIGIN' -o mnist_idx

mnist_idx_static: examples/mnist_idx.c include/tkm.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/mnist_idx.c libtkm.a $(LDFLAGS) -o mnist_idx_static

cifar10_bin: examples/cifar10_bin.c include/tkm.h libtkm.so
	$(CC) -O2 -Iinclude examples/cifar10_bin.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o cifar10_bin

cifar10_bin_static: examples/cifar10_bin.c include/tkm.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/cifar10_bin.c libtkm.a $(LDFLAGS) -o cifar10_bin_static

hf_llm_chat: examples/hf_llm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_llm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_llm_chat

hf_llm_chat_static: examples/hf_llm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_llm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c libtkm.a $(LDFLAGS) -o hf_llm_chat_static

tkm_serve: examples/tkm_serve.c examples/hf_common.h examples/hf_diffusion_common.h src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h libtkm.so
	$(CC) -O2 -Iinclude examples/tkm_serve.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c -L. -ltkm -lpthread -lm -Wl,-rpath,'$$ORIGIN' -o tkm_serve

tkm_serve_static: examples/tkm_serve.c examples/hf_common.h examples/hf_diffusion_common.h src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h include/tkm_audio.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tkm_serve.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c src/tkm_audio.c libtkm.a -Xcompiler -pthread $(LDFLAGS) -o tkm_serve_static

hf_vlm_chat: examples/hf_vlm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_vlm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_vlm_chat

hf_vlm_chat_static: examples/hf_vlm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_grammar.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_vlm_chat.c src/tkm_tokenizer.c src/tkm_grammar.c src/tkm_image.c libtkm.a $(LDFLAGS) -o hf_vlm_chat_static

hf_whisper_asr: examples/hf_whisper_asr.c src/tkm_tokenizer.c src/tkm_audio.c include/tkm.h include/tkm_tokenizer.h include/tkm_audio.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_whisper_asr.c src/tkm_tokenizer.c src/tkm_audio.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_whisper_asr

hf_whisper_asr_static: examples/hf_whisper_asr.c src/tkm_tokenizer.c src/tkm_audio.c include/tkm.h include/tkm_tokenizer.h include/tkm_audio.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_whisper_asr.c src/tkm_tokenizer.c src/tkm_audio.c libtkm.a $(LDFLAGS) -o hf_whisper_asr_static

align_finetune: examples/align_finetune.c src/tkm_tokenizer.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/align_finetune.c src/tkm_tokenizer.c src/tkm_image.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o align_finetune

align_finetune_static: examples/align_finetune.c src/tkm_tokenizer.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/align_finetune.c src/tkm_tokenizer.c src/tkm_image.c libtkm.a $(LDFLAGS) -o align_finetune_static

tiny_llm_train: examples/tiny_llm_train.c src/tkm_tokenizer.c include/tkm.h include/tkm_tokenizer.h libtkm.so
	$(CC) -O2 -Iinclude examples/tiny_llm_train.c src/tkm_tokenizer.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o tiny_llm_train

tiny_llm_train_static: examples/tiny_llm_train.c src/tkm_tokenizer.c include/tkm.h include/tkm_tokenizer.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tiny_llm_train.c src/tkm_tokenizer.c libtkm.a $(LDFLAGS) -o tiny_llm_train_static

qlora_finetune: examples/qlora_finetune.c src/tkm_tokenizer.c include/tkm.h include/tkm_tokenizer.h libtkm.so
	$(CC) -O2 -Iinclude examples/qlora_finetune.c src/tkm_tokenizer.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o qlora_finetune

qlora_finetune_static: examples/qlora_finetune.c src/tkm_tokenizer.c include/tkm.h include/tkm_tokenizer.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/qlora_finetune.c src/tkm_tokenizer.c libtkm.a $(LDFLAGS) -o qlora_finetune_static

tiny_diffusion_train: examples/tiny_diffusion_train.c src/tkm_image.c include/tkm.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/tiny_diffusion_train.c src/tkm_image.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o tiny_diffusion_train

tiny_diffusion_train_static: examples/tiny_diffusion_train.c src/tkm_image.c include/tkm.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/tiny_diffusion_train.c src/tkm_image.c libtkm.a $(LDFLAGS) -o tiny_diffusion_train_static

hf_diffusion: examples/hf_diffusion.c examples/hf_common.h examples/hf_diffusion_common.h src/tkm_tokenizer.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.so
	$(CC) -O2 -Iinclude examples/hf_diffusion.c src/tkm_tokenizer.c src/tkm_image.c -L. -ltkm -lm -Wl,-rpath,'$$ORIGIN' -o hf_diffusion

hf_diffusion_static: examples/hf_diffusion.c examples/hf_common.h examples/hf_diffusion_common.h src/tkm_tokenizer.c src/tkm_image.c include/tkm.h include/tkm_tokenizer.h include/tkm_image.h libtkm.a
	$(NVCC) $(CFLAGS) $(ARCH) examples/hf_diffusion.c src/tkm_tokenizer.c src/tkm_image.c libtkm.a $(LDFLAGS) -o hf_diffusion_static

clean:
	rm -rf build .tkm_cache tkm tkm_audit mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static hf_diffusion hf_diffusion_static tiny_diffusion_train tiny_diffusion_train_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static *.so *.a *.cu.out *.ptx

.PHONY: all clean tkm_audit mnist_idx mnist_idx_static cifar10_bin cifar10_bin_static hf_llm_chat hf_llm_chat_static hf_vlm_chat hf_vlm_chat_static hf_whisper_asr hf_whisper_asr_static hf_diffusion hf_diffusion_static tiny_diffusion_train tiny_diffusion_train_static tkm_serve tkm_serve_static tiny_llm_train tiny_llm_train_static qlora_finetune qlora_finetune_static align_finetune align_finetune_static
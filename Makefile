torchrun_intra = torchrun --standalone --nproc-per-node
ngpu ?= $(shell nvidia-smi -L | wc -l)
MASTER_ADDR ?= localhost
MASTER_PORT ?= 29700
master ?= $(MASTER_ADDR)
port ?= $(MASTER_PORT)

dbg ?= 0

automodel-sft-llama3-2-1b-squad:
	automodel --nproc-per-node 8 examples/llm_finetune/llama3_2/llama3_2_1b_squad.yaml 

automodel-bench-qw3-30b-h100x8:
	automodel --nproc-per-node 8 examples/llm_benchmark/qwen/qwen3_moe_30b_te_deepep.yaml

sft-llama3-2-1b-squad:
	$(torchrun_intra) $(ngpu) nemo_automodel/recipes/llm/train_ft.py \
		-c examples/llm_finetune/llama3_2/llama3_2_1b_squad.yaml

bench-qw3-30b-torch:
	DBG_ATTACH=$(dbg) \
	$(torchrun_intra) $(ngpu) nemo_automodel/recipes/llm/benchmark.py \
		-c examples/llm_benchmark/qwen/qwen3_moe_30b_torch.yaml

bench-qw3-30b-h100x8-te-deepep:
	DBG_ATTACH=$(dbg) \
	$(torchrun_intra) $(ngpu) nemo_automodel/recipes/llm/benchmark.py \
		-c examples/llm_benchmark/qwen/qwen3_moe_30b_te_deepep.yaml

bench-glm4.7-flash-h100x8-te-deepep:
	DBG_ATTACH=$(dbg) \
		$(torchrun_intra) $(ngpu) nemo_automodel/recipes/llm/benchmark.py \
		-c examples/llm_benchmark/glm/glm_4.7_flash_te_deepep.yaml

bench-glm4.7-flash-b200x4-mok:
	DBG_ATTACH=$(dbg) \
	PYTHONPATH=/opt/mixture-of-kittens/ \
		$(torchrun_intra) $(ngpu) nemo_automodel/recipes/llm/benchmark.py \
		-c examples/llm_benchmark/glm/glm_4.7_flash_mok_4gpu.yaml

test-mok-experts:
	pytest tests/unit_tests/moe/test_mok_experts.py -v

# copy makefile over
# vs-hf-login
# git reset --hard
# git checkout main
# git pull
# commit: a12b237e (around aug23, 24 in other part of the world)

# cd /opt
# git clone https://github.com/vuiseng9/mixture-of-kittens
# git checkout repro
# make install-for-b200

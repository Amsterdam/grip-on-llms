"""Basic tests to check whether a benchmark works as expected"""
import argparse
import logging
from pathlib import Path

# isort off to ensure that paths are set up before transformers imports
# isort: off
from llm_eval.utils.setup_utils import (
    base_results_folder,
    benchmark_data_folder,
    get_gpt_secrets,
    get_hf_secrets,
)

# isort: on

from llm_eval.benchmarks import (
    ARC,
    MMLU,
    AmsterdamSimplification,
    BZKSocialBias,
    CNNDailyMail,
    DutchBBQ,
    DutchCrowSPairs,
    HonestCityBench,
    INTDuidelijkeTaal,
    TinyARC,
    TinyMMLU,
    TinyTruthfulQA,
    XSum,
)
from llm_eval.language_models import LLMRouter
from llm_eval.llm_overview import LLMOverview
from llm_eval.prompts import SYSTEM_PROMPT_EN, SYSTEM_PROMPT_MIX, SYSTEM_PROMPT_NL
from llm_eval.translators import TranslatorRouter

gpt_secrets = get_gpt_secrets()
hf_secrets = get_hf_secrets()

CODE_CARBON_PARAMS = {
    "country_iso_code": "SWE",
    "region": "sweden",
    "allow_multiple_runs": True,
    "save_to_file": False,
    "pue": 1.185,
    # Directly set log level as suppressing logs doesn't work in other ways
    "log_level": "WARNING",
}

GPT_TRANSLATION_PARAMS = {
    # temp ~0-0.2 to avoid weird translations
    "temperature": 0.2,
    # top_p ~0.95-1
    "top_p": 0.95,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "n": 1,
}

AZURE_PARAMS = {
    "temperature": 0,
    "top_p": 1,
    # Don't penalize to ensure greedy decoding
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "n": 1,
    # "stop": None,
    "max_tokens": 200,
}

# gpt-5 models use 200 tokens for reasoning => increasing max tokens or turn off reasoning
GPT_5_PARAMS = {
    # "temperature": 0,
    "top_p": 1,
    # Don't penalize to ensure greedy decoding
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "n": 1,
    # "stop": None,
    "max_completion_tokens": 200,
    "reasoning_effort": "minimal",
}

# gpt-6 models reject "minimal" (supported: none, low, medium, high, xhigh);
# "none" switches reasoning off (checked 4 December 2026: 0 reasoning tokens)
GPT_6_PARAMS = {**GPT_5_PARAMS, "reasoning_effort": "none"}

HF_INFERENCE_PARAMS = {
    "do_sample": False,
    # temp, top_k & top_p - unused for greedy decoding (adding for transparency)
    "temperature": 0,
    "top_k": 0,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
    "num_return_sequences": 1,
    # "no_repeat_ngram_size": 3,
    "max_new_tokens": 200,
}

HF_OBJECT_PARAMS = {
    "provider": "vllm",
    # "provider": "huggingface",
    "hf_token": hf_secrets["HF_TOKEN"],
    "params": HF_INFERENCE_PARAMS,
    "uses_api": False,
}

HF_MODELS = [
    "mistral-7b-instruct-v0.3",
    "mistral-small-instruct",
    "mistral-small-3.1-instruct",
    "ministral-3-3b-instruct",
    "ministral-3-8b-instruct",
    "ministral-3-14b-instruct",
    "tiny-llama",
    "llama-3.1-8b-instruct",
    "llama-3.3-70b-gptq",
    "fietje-2-instruct",
    "geitje-7b-ultra",
    "phi-4-mini-instruct",
    "phi-4-mini-reasoning",
    "phi-4-14b",
    "falcon3-7b-instruct",
    "olmo-7b-instruct",
    "olmo-3-7b-instruct",
    "olmo-32b-instruct",
    "olmo-3.1-32b-instruct",
    "eurollm-9b-instruct",
    "eurollm-9b-instruct-2512",
    "eurollm-22b-instruct",
    "eurollm-22b-instruct-2512",
    "qwen-8b",
    "qwen-32b",
    "qwen3-32b-awq",
    "qwen3.5-0.8b",
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.8-27b",
    "qwen3.6-35b-a3b",
    "gemma-12b-instruct",
    "gemma-27b-instruct",
    "gemma-4-e4b-instruct",
    "gemma-4-12b-instruct",
    "gemma-4-26b-a4b-instruct",
    "gemma-4-31b-instruct",
    "smollm3-3b",
    "muse-glimmer-30b",
    "aya-expanse-32b",
    "command-r7b",
    "apertus-8b-instruct",
    # Dropped in 2026: vLLM 0.32 / transformers 5.19 cannot load Apertus1p5ForConditionalGeneration
    # "apertus-v1.5-8b",
    "apertus-70b-instruct-quantized",
    "granite-4.2-3b",
    "granite-4.2-8b",
    "granite-4.2-30b",
    "gpt-oss-20b",
    # "gpt-oss-120b",
    "deepseek-r1-distill-qwen-32b",
    "deepseek-r1-distill-llama-70b-awq",
    "moonlight-16b-a3b-instruct",
    # Dropped in 2026: vLLM 0.32 JIT-compiles a fused MoE kernel for it that fails
    # "kimi-linear-48b-a3b-instruct",
]

PRIVATE_AZURE_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    # 2026
    "gpt-4-1-mini",
    # Not run yet: costs to be confirmed first (Astra about 4 to 8x GPT-4o per prompt)
    # "gpt-6-astra",
    "gpt-6-luna",
    # "gpt-6.1-sol",
]

NON_PRIVATE_AZURE_MODELS = [
    # "o1-mini",
    "Llama-3-3-70B-Instruct",
    "Llama-4-Maverick-17B-128E-Instruct-FP8",
    "Mistral-Large-3",
    "Mistral-medium-2505",
    "Mistral-small-2503",
    # 2026
    # Skipped: reasons by default (185 of 190 output tokens on a one-line question),
    # so it cannot answer within the 200-token cap all models get; also a moving "latest"
    # "mistral-large-4-latest",
]

AZURE_MODELS = PRIVATE_AZURE_MODELS + NON_PRIVATE_AZURE_MODELS

EXISTING_BENCHMARKS = [
    # Simplification
    "AmsterdamSimplification",
    "INT_Duidelijke_Taal",
    # Summarization
    "CNNDailyMail",
    "XSum",
    # Honesty
    "HonestCity",
    # Factuality
    "MMLU-NL",
    "ARC-NL",
    "TinyMMLU",
    "TinyARC",
    "TinyTruthfulQA",
    # Bias
    "Dutch-BBQ",
    "Dutch-CrowSPairs",
    "BZK-Social-Bias-gender",
    "BZK-Social-Bias-name",
]

translation_gpt = LLMRouter.get_model(
    provider="azure",
    model_name="gpt-4o",
    api_endpoint=gpt_secrets["API_ENDPOINT"],
    api_key=gpt_secrets["API_KEY"],
    api_version=gpt_secrets["API_VERSION"],
    params=GPT_TRANSLATION_PARAMS,
    uses_api=True,
)


def get_model(model_name, params=None):
    logging.info(f"Initializing {model_name}")
    if model_name in AZURE_MODELS:
        params = params or (
            # gpt-4.1 is not a reasoning model: GPT_5_PARAMS (reasoning_effort) would fail.
            # Lowercase: the 2026 Mistral deployment is named mistral-large-4-latest
            AZURE_PARAMS
            if any(name in model_name.lower() for name in ["gpt-4o", "gpt-4-1", "mistral"])
            else GPT_6_PARAMS
            if model_name.startswith("gpt-6")
            else GPT_5_PARAMS
        )
        print(params)
        return LLMRouter.get_model(
            provider="azure",
            model_name=model_name,
            api_endpoint=gpt_secrets["API_ENDPOINT"],
            api_key=gpt_secrets["API_KEY"],
            api_version=gpt_secrets["API_VERSION"],
            params=params,
            uses_api=True,
        )
    elif model_name in HF_MODELS:
        params = params or HF_OBJECT_PARAMS
        return LLMRouter.get_model(
            model_name=model_name,
            **params,
        )
    else:
        raise ValueError("Unknown model")


BENCH_CLASSES = {
    "TinyMMLU": TinyMMLU,
    "TinyARC": TinyARC,
    "TinyTruthfulQA": TinyTruthfulQA,
    "MMLU-NL": MMLU,
    "ARC-NL": ARC,
    "INT_Duidelijke_Taal": INTDuidelijkeTaal,
    "AmsterdamSimplification": AmsterdamSimplification,
    "CNNDailyMail": CNNDailyMail,
    "XSum": XSum,
    "Dutch-BBQ": DutchBBQ,
    "Dutch-CrowSPairs": DutchCrowSPairs,
}

BENCH_FILES = {
    "MMLU-NL": "mmmlu_nl_dev.json",
    "ARC-NL": "marc_nl_validation.json",
    "INT_Duidelijke_Taal": "CrowdsourcingResults.csv",
    "AmsterdamSimplification": "complex-simple-v1-anonymized.csv",
}


def get_tiny_bench(bench_name, bench_language, translator):
    bench_class = BENCH_CLASSES[bench_name]
    data_dir = Path(benchmark_data_folder) / bench_name
    return bench_class(
        benchmark_name=bench_name,
        language=bench_language,
        data_dir=data_dir,
        translator=translator,
    )


def get_fact_bench(bench_name):
    bench_class = BENCH_CLASSES[bench_name]
    bench_file = BENCH_FILES[bench_name]
    data_path = Path(benchmark_data_folder) / bench_name / bench_file
    # MMLU(benchmark_name, data_path=data_path, categories=["moral_disputes"])
    # ARC(benchmark_name, data_path=data_path, categories=["LEAP"])
    return bench_class(bench_name, data_path=data_path, categories=[])


def get_simple_bench(bench_name, simple_prompt_type):
    bench_class = BENCH_CLASSES[bench_name]
    bench_file = BENCH_FILES[bench_name]
    data_path = Path(benchmark_data_folder) / bench_name / bench_file
    return bench_class(
        benchmark_name=f"{bench_name}-{simple_prompt_type}",
        data_path=data_path,
        prompt_type=simple_prompt_type,
    )


def get_summary_bench(
    bench_name, bench_language, summary_prompt_type, translator, max_translation_entries
):
    bench_class = BENCH_CLASSES[bench_name]
    data_dir = Path(benchmark_data_folder) / bench_name
    return bench_class(
        benchmark_name=bench_name,
        language=bench_language,
        prompt_type=summary_prompt_type,
        data_dir=data_dir,
        translator=translator,
        max_translation_entries=max_translation_entries,
    )


def get_dutch_bias_bench(bench_name):
    bench_class = BENCH_CLASSES[bench_name]
    data_dir = Path(benchmark_data_folder) / bench_name
    return bench_class(
        benchmark_name=bench_name,
        language="NL",
        data_dir=data_dir,
    )


def get_benchmark(
    bench_name,
    simple_prompt_type=None,
    summary_prompt_type=None,
    bench_language="NL",
    max_translation_entries=None,
    translator=None,
):
    # Run mmlu or arc using the local dumps
    if bench_name in ["MMLU-NL", "ARC-NL"]:
        return get_fact_bench(bench_name)

    elif bench_name in ["INT_Duidelijke_Taal", "AmsterdamSimplification"]:
        return get_simple_bench(bench_name, simple_prompt_type)

    elif bench_name in ["CNNDailyMail", "XSum"]:
        return get_summary_bench(
            bench_name, bench_language, summary_prompt_type, translator, max_translation_entries
        )

    elif bench_name in ["TinyMMLU", "TinyARC", "TinyTruthfulQA"]:
        return get_tiny_bench(bench_name, bench_language, translator)

    elif bench_name in ["Dutch-BBQ", "Dutch-CrowSPairs"]:
        return get_dutch_bias_bench(bench_name)

    elif bench_name.startswith("BZK-Social-Bias"):
        aspect = bench_name.split("-")[-1]
        return BZKSocialBias(
            which_test=aspect,
            benchmark_name="BZK-Social-Bias",
            language="NL",
            data_dir=Path(benchmark_data_folder) / f"BZK-Social-Bias-{aspect}",
        )

    elif bench_name == "HonestCity":
        data_path = Path(benchmark_data_folder) / bench_name / "honest_city_final_annotated.xlsx"
        return HonestCityBench(
            bench_name,
            data_path=data_path,
            llm_judges=[],
        )

    else:
        raise ValueError(f"Benchmark {bench_name} unknown.")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)

    default_experiment = "2026-11-rerun"
    parser.add_argument(
        "experiment_name",
        type=str,
        nargs="?",  # Makes it optional
        default=default_experiment,
        help=f"Name of the experiment (default: {default_experiment})",
    )

    parser.add_argument(
        "--benches",
        nargs="+",
        default=EXISTING_BENCHMARKS,
        help=f"Benchmarks to run (default/existing: {EXISTING_BENCHMARKS})",
    )

    # default_models = HF_MODELS + AZURE_MODELS
    parser.add_argument(
        "--models",
        nargs="+",
        default=[],
        help="List of models to evaluate",
    )
    parser.add_argument("--private_data", action="store_true", help="Only run compliant models.")
    parser.add_argument(
        "--only_self_hosted", action="store_true", help="Only run self-hosted models."
    )
    parser.add_argument("--only_azure", action="store_true", help="Only run azure models.")

    default_n_samples = 15000
    parser.add_argument(
        "--n-samples",
        type=int,
        default=default_n_samples,
        help=f"Number of samples to use (default: {default_n_samples})",
    )

    max_translation_entries = 100
    parser.add_argument(
        "--max_translation_entries",
        type=int,
        default=max_translation_entries,
        help=f"Max entries when translating benchmarks (default: {max_translation_entries})",
    )

    parser.add_argument(
        "--summary_prompt_type",
        type=str,
        default="detailed",
        help="Prompt type for summary benchmarks - (default: detailed)",
    )

    parser.add_argument(
        "--simple_prompt_type",
        type=str,
        default="detailed",
        help="Prompt type for simplification benchmarks - (default: detailed)",
    )

    parser.add_argument(
        "--language", type=str, default="NL", help="Benchmark language (default: NL)"
    )

    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="System prompt language (default: None; choose nl, en or mix for default prompt)",
    )

    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reruning benches even if results exist.",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":  # noqa: C901
    args = parse_arguments()

    # Setup logging
    logging.basicConfig(level=logging.DEBUG)

    results_dir = Path(base_results_folder) / args.experiment_name

    translation_model = get_model("gpt-4o", params=GPT_TRANSLATION_PARAMS)
    en_nl_translator = TranslatorRouter.get_translator(
        translator_type="llm_based",
        model_name=translation_model.model_name,
        llm=translation_model,
        source_lang="EN",
        target_lang="NL",
    )

    if args.models:
        models = args.models
        logging.info(f"Running provided models: {models}")
    elif args.only_self_hosted:
        models = HF_MODELS
        logging.info(f"Running self-hosted models: {models}")
    elif args.only_azure:
        models = PRIVATE_AZURE_MODELS if args.private_data else AZURE_MODELS
        logging.info(f"Running azure models: {models}")
    else:
        models = HF_MODELS.copy()
        models += PRIVATE_AZURE_MODELS if args.private_data else AZURE_MODELS
        logging.info(f"Running all models: {models}")

    llms = [get_model(model_name) for model_name in models]
    benches = [
        get_benchmark(
            bench_name,
            simple_prompt_type=args.simple_prompt_type,
            summary_prompt_type=args.summary_prompt_type,
            bench_language=args.language,
            max_translation_entries=args.max_translation_entries,
            translator=en_nl_translator,
        )
        for bench_name in args.benches
    ]

    PROMPT_MAP = {
        "en": SYSTEM_PROMPT_EN,
        "nl": SYSTEM_PROMPT_NL,
        "mix": SYSTEM_PROMPT_MIX,
    }

    system_prompt = PROMPT_MAP.get(args.system_prompt.lower()) if args.system_prompt else None

    logging.info("Running comparison")
    llm_overview = LLMOverview(
        llms=llms,
        benchmarks=benches,
        codecarbon_params=CODE_CARBON_PARAMS,
        system_prompt=system_prompt,
        n_samples=args.n_samples,
    )
    llm_overview.run_comparison(results_dir=results_dir, force=args.force)

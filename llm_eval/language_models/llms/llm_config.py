"""
Mapping of model names to full HF model ids with H100-optimized profiles.
Each model is assigned to the appropriate H100 profile category based on parameter count.
"""

MODEL_MAPPING = {
    # TINY MODELS (1B-3B) - H100 "tiny" profile
    "tiny-llama": {
        "id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "model_size": "tiny",
        "kwargs": {},
    },
    "llama-3.2-3b-instruct": {
        "id": "meta-llama/Llama-3.2-3B-Instruct",
        "model_size": "tiny",
        "kwargs": {},
    },
    "phi-4-mini-instruct": {
        "id": "microsoft/Phi-4-mini-instruct",
        "model_size": "tiny",
        "kwargs": {},
    },
    "ministral-3-3b-instruct": {
        "id": "mistralai/Ministral-3-3B-Instruct-2512",
        "model_size": "tiny",
        "kwargs": {
            "loading": {
                "config_format": "mistral",
                "load_format": "mistral",
            },
        },
    },
    # Reasoning model; answer directly, as for the DeepSeek R1 distills
    "phi-4-mini-reasoning": {
        "id": "microsoft/Phi-4-mini-reasoning",
        "model_size": "tiny",
        "kwargs": {
            "template": {
                "force_no_thinking": True,
            }
        },
    },
    "smollm3-3b": {
        "id": "HuggingFaceTB/SmolLM3-3B",
        "model_size": "tiny",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "fietje-2-instruct": {
        "id": "BramVanroy/fietje-2-instruct",
        "model_size": "tiny",
        "kwargs": {},
    },
    "qwen3.5-0.8b": {
        "id": "Qwen/Qwen3.5-0.8B",
        "model_size": "tiny",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    # SMALL MODELS (3B-8B) - H100 "small" profile
    "falcon3-7b-instruct": {
        "id": "tiiuae/Falcon3-7B-Instruct",
        "model_size": "small",
        "kwargs": {},
    },
    "mistral-7b-instruct-v0.3": {
        "id": "mistralai/Mistral-7B-Instruct-v0.3",
        "model_size": "small",
        "kwargs": {},
    },
    "ministral-3-8b-instruct": {
        "id": "mistralai/Ministral-3-8B-Instruct-2512",
        "model_size": "small",
        "kwargs": {
            "loading": {
                "config_format": "mistral",
                "load_format": "mistral",
            },
        },
    },
    "llama-3.1-8b-instruct": {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "model_size": "small",
        "kwargs": {},
    },
    "olmo-7b-instruct": {
        "id": "allenai/OLMo-2-1124-7B-Instruct",
        "model_size": "small",
        "kwargs": {},
    },
    "olmo-3-7b-instruct": {
        "id": "allenai/Olmo-3-7B-Instruct",
        "model_size": "small",
        "kwargs": {},
    },
    "qwen-8b": {
        "id": "Qwen/Qwen3-8B",
        "model_size": "small",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "qwen3.5-4b": {
        "id": "Qwen/Qwen3.5-4B",
        "model_size": "small",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "command-r7b": {
        "id": "CohereLabs/c4ai-command-r7b-12-2024",
        "model_size": "small",
        "kwargs": {},
    },
    "geitje-7b-ultra": {
        "id": "BramVanroy/GEITje-7B-ultra",
        "model_size": "small",
        "kwargs": {},
    },
    "apertus-8b-instruct": {
        "id": "swiss-ai/Apertus-8B-Instruct-2509",
        "model_size": "small",
        "kwargs": {},
    },
    # Apertus1p5ForConditionalGeneration is not supported by vLLM 0.32 / transformers 5.19 yet,
    # so loading fails. Once supported, check its thinking mode before trusting results.
    "apertus-v1.5-8b": {
        "id": "swiss-ai/Apertus-v1.5-8B",
        "model_size": "small",
        "kwargs": {},
    },
    "granite-4.2-8b": {
        "id": "ibm-granite/granite-4.2-8b",
        "model_size": "small",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "moonlight-16b-a3b-instruct": {
        "id": "moonshotai/Moonlight-16B-A3B-Instruct",
        "model_size": "medium",
        "kwargs": {},
    },
    "gemma-4-e4b-instruct": {
        "id": "google/gemma-4-E4B-it",
        "model_size": "small",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "granite-4.2-3b": {
        "id": "ibm-granite/granite-4.2-3b",
        "model_size": "tiny",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    # MEDIUM MODELS (8B-20B) - H100 "medium" profile
    "eurollm-9b-instruct": {
        "id": "utter-project/EuroLLM-9B-Instruct",
        "model_size": "medium",
        "kwargs": {},
    },
    "eurollm-9b-instruct-2512": {
        "id": "utter-project/EuroLLM-9B-Instruct-2512",
        "model_size": "medium",
        "kwargs": {},
    },
    "gemma-12b-instruct": {
        "id": "google/gemma-3-12b-it",
        "model_size": "medium",
        "kwargs": {},
    },
    "gemma-4-12b-instruct": {
        "id": "google/gemma-4-12B-it",
        "model_size": "medium",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "gpt-oss-20b": {
        "id": "openai/gpt-oss-20b",
        "model_size": "medium",
        "kwargs": {},
    },
    "ministral-3-14b-instruct": {
        "id": "mistralai/Ministral-3-14B-Instruct-2512",
        "model_size": "medium",
        "kwargs": {
            "loading": {
                "config_format": "mistral",
                "load_format": "mistral",
            },
        },
    },
    "phi-4-14b": {
        "id": "microsoft/phi-4",
        "model_size": "medium",
        "kwargs": {},
    },
    "qwen3.5-9b": {
        "id": "Qwen/Qwen3.5-9B",
        "model_size": "medium",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    # LARGE MODELS (20B-40B) - H100 "large" profile
    "mistral-small-instruct": {
        "id": "mistralai/Mistral-Small-24B-Instruct-2501",
        "model_size": "large",
        "kwargs": {},
    },
    "mistral-small-3.1-instruct": {
        "id": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "model_size": "large",
        "kwargs": {
            "loading": {
                "config_format": "mistral",
                "load_format": "mistral",
            },
        },
    },
    "eurollm-22b-instruct": {
        "id": "utter-project/EuroLLM-22B-Instruct-Preview",
        "model_size": "large",
        "kwargs": {},
    },
    "eurollm-22b-instruct-2512": {
        "id": "utter-project/EuroLLM-22B-Instruct-2512",
        "model_size": "large",
        "kwargs": {},
    },
    "gemma-27b-instruct": {
        "id": "google/gemma-3-27b-it",
        "model_size": "large",
        "kwargs": {},
    },
    "gemma-4-26b-a4b-instruct": {
        "id": "google/gemma-4-26B-A4B-it",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "gemma-4-31b-instruct": {
        "id": "google/gemma-4-31B-it",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "olmo-32b-instruct": {
        "id": "allenai/OLMo-2-0325-32B-Instruct",
        "model_size": "large",
        "kwargs": {},
    },
    "olmo-3.1-32b-instruct": {
        "id": "allenai/Olmo-3.1-32B-Instruct",
        "model_size": "large",
        "kwargs": {},
    },
    "qwen-32b": {
        "id": "Qwen/Qwen3-32B",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "qwen3-32b-awq": {
        "id": "Qwen/Qwen3-32B-AWQ",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "qwen3.8-27b": {
        "id": "Qwen/Qwen3.8-27B",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    # MoE, 36B total / 3B active; same architecture as Qwen3.5 (Qwen3_5Moe), supported by vLLM 0.32
    "qwen3.6-35b-a3b": {
        "id": "Qwen/Qwen3.6-35B-A3B",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    # Always reasons (strength low..xhigh, no off switch). Reasoning goes to a separate
    # "to=self" channel; starting the "to=user" channel makes it answer directly,
    # as force_no_thinking does for <think> models. Supported by vLLM 0.32.
    "muse-glimmer-30b": {
        "id": "meta-models/Muse-Glimmer-30B",
        "model_size": "large",
        "kwargs": {
            "template": {
                "reasoning_strength": "low",
                "force_no_thinking": " to=user<|message|>",
            }
        },
    },
    "aya-expanse-32b": {
        "id": "CohereLabs/aya-expanse-32b",
        "model_size": "large",
        "kwargs": {},
    },
    "granite-4.2-30b": {
        "id": "ibm-granite/granite-4.2-30b",
        "model_size": "large",
        "kwargs": {
            "template": {
                "enable_thinking": False,
            }
        },
    },
    "kimi-linear-48b-a3b-instruct": {
        "id": "cyankiwi/Kimi-Linear-48B-A3B-Instruct-AWQ-4bit",
        "model_size": "large",
        "kwargs": {
            "loading": {
                "quantization": None,
                # The tokenizer code bundled with this quantized copy imports bytes_to_unicode,
                # which transformers 5 no longer provides; use the original repo's tokenizer.
                "tokenizer": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
            },
        },
    },
    "deepseek-r1-distill-qwen-32b": {
        "id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "model_size": "large",
        "kwargs": {
            "template": {
                "force_no_thinking": True,
            }
        },
    },
    # "llama-3.3-70b-instruct": {
    #     "id": "meta-llama/Llama-3.3-70B-Instruct",
    #     "model_size": "xlarge",
    #     "kwargs": {},
    # },
    "llama-3.3-70b-gptq": {
        "id": "shuyuej/Llama-3.3-70B-Instruct-GPTQ",
        "model_size": "xlarge",
        "kwargs": {
            "loading": {
                "quantization": "gptq_marlin",
            },
        },
    },
    "deepseek-r1-distill-llama-70b-awq": {
        "id": "Valdemardi/DeepSeek-R1-Distill-Llama-70B-AWQ",
        "model_size": "xlarge",
        "kwargs": {
            "loading": {
                "quantization": "awq_marlin",
                "dtype": "float16",
            },
            "template": {
                "force_no_thinking": True,
            },
        },
    },
    "apertus-70b-instruct-quantized": {
        "id": "RedHatAI/Apertus-70B-Instruct-2509-quantized.w4a16",
        "model_size": "large",
        "kwargs": {},
    },
    "gpt-oss-120b": {
        "id": "openai/gpt-oss-120b",
        "model_size": "large",
        "kwargs": {},
    },
}

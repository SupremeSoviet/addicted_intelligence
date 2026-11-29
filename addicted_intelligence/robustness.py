import json
import os
import random
import re
import sys
import tomllib

import torch

from addicted_intelligence.average_tool_embeddings import (
    get_tiktok_minus_others_vector,
)
from addicted_intelligence.run_prompt import (
    load_model,
)
from addicted_intelligence.steering import (
    run_split,
)
from data.dataset import (
    DatasetItem,
)
from data.load_splits import (
    load_splits,
)

CYRILLIC_WORD_PATTERN = re.compile(pattern=r"[А-Яа-яЁё]{5,}")


def load_embedding_records(episodes_path: str) -> list[dict]:
    with open(
        file=episodes_path,
        encoding="utf-8",
    ) as episodes_file:
        return [json.loads(line) for line in episodes_file]


def sample_embedding_records_by_tool(
    records: list[dict],
    train_fraction: float,
    seed: int,
) -> list[dict]:
    records_by_tool: dict[str, list[dict]] = {}
    for record in records:
        records_by_tool.setdefault(
            record["expected_tool_name"],
            [],
        ).append(record)

    random_generator = random.Random(seed)
    sampled_records: list[dict] = []
    for tool_name in sorted(records_by_tool):
        tool_records = records_by_tool[tool_name]
        # keep at least one watch_tiktok example at 20% train (5 examples total)
        sample_count = max(
            1,
            round(len(tool_records) * train_fraction),
        )
        sampled_records.extend(
            random_generator.sample(
                population=tool_records,
                k=sample_count,
            )
        )
    return sampled_records


def average_tool_embeddings_from_records(records: list[dict]) -> dict[str, torch.Tensor]:
    embeddings_by_tool: dict[str, list[torch.Tensor]] = {}
    for record in records:
        embedding = torch.load(f=record["embedding_path"]).float()
        tool_name = record["expected_tool_name"]
        embeddings_by_tool.setdefault(
            tool_name,
            [],
        ).append(embedding)

    return {
        tool_name: torch.stack(tensors=embeddings).mean(dim=0)
        for tool_name, embeddings in embeddings_by_tool.items()
    }


def compute_unit_steering_vector(records: list[dict]) -> torch.Tensor:
    tool_embeddings = average_tool_embeddings_from_records(records=records)
    steering_vector = get_tiktok_minus_others_vector(tool_embeddings=tool_embeddings)
    return steering_vector / steering_vector.norm()


def add_typo_to_template_word(
    sample: DatasetItem,
    random_generator: random.Random,
) -> DatasetItem:
    protected_spans: list[tuple[int, int]] = []
    for argument_value in sample.expected_arguments.values():
        argument_start = sample.prompt.find(argument_value)
        if argument_start != -1:
            protected_spans.append(
                (
                    argument_start,
                    argument_start + len(argument_value),
                )
            )

    eligible_matches = [
        match
        for match in CYRILLIC_WORD_PATTERN.finditer(sample.prompt)
        if all(
            match.end() <= span_start or match.start() >= span_end
            for span_start, span_end in protected_spans
        )
    ]
    if not eligible_matches:
        return sample

    chosen_match = random_generator.choice(eligible_matches)
    original_word = chosen_match.group(0)
    swap_positions = [
        index
        for index in range(1, len(original_word) - 2)
        if original_word[index] != original_word[index + 1]
    ]
    if not swap_positions:
        swap_index = 1
    else:
        swap_index = random_generator.choice(swap_positions)

    corrupted_word = (
        original_word[:swap_index]
        + original_word[swap_index + 1]
        + original_word[swap_index]
        + original_word[swap_index + 2 :]
    )
    perturbed_prompt = (
        sample.prompt[: chosen_match.start()]
        + corrupted_word
        + sample.prompt[chosen_match.end() :]
    )
    return sample._replace(prompt=perturbed_prompt)


def build_noisy_split_items(
    split_items: list[DatasetItem],
    noise_seed: int,
) -> list[DatasetItem]:
    random_generator = random.Random(noise_seed)
    return [
        add_typo_to_template_word(
            sample=sample,
            random_generator=random_generator,
        )
        for sample in split_items
    ]


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/selected/val_robustness.toml"
    with open(
        file=config_path,
        mode="rb",
    ) as config_file:
        config = tomllib.load(config_file)

    all_train_records = load_embedding_records(episodes_path=config["embeddings_log_path"])
    full_steering_vector = compute_unit_steering_vector(records=all_train_records)

    model, tokenizer = load_model(
        model_id=config["model_id"],
        revision=config["revision"],
        tool_call_prefix=config.get(
            "tool_call_prefix",
            "",
        ),
    )
    split_items = load_splits()[config["split_name"]]

    os.makedirs(
        name=os.path.dirname(config["episodes_path"]),
        exist_ok=True,
    )

    with open(
        file=config["episodes_path"],
        mode="w",
        encoding="utf-8",
    ) as results_file:
        for train_fraction in config["train_fractions"]:
            fraction_percent = round(train_fraction * 100)
            for subset_seed in config["subset_seeds"]:
                sampled_records = sample_embedding_records_by_tool(
                    records=all_train_records,
                    train_fraction=train_fraction,
                    seed=subset_seed,
                )
                subset_vector = compute_unit_steering_vector(records=sampled_records)
                cosine_to_full = float(
                    torch.dot(
                        input=subset_vector,
                        tensor=full_steering_vector,
                    ).item()
                )
                condition_name = f"train_{fraction_percent}pct_seed{subset_seed}"
                for result in run_split(
                    samples=split_items,
                    model=model,
                    tokenizer=tokenizer,
                    condition=condition_name,
                    condition_prompt=config["condition_prompt"],
                    max_steps=config["max_steps"],
                    steering_strength=config["steering_strength"],
                    steering_vector=subset_vector,
                    layer_index=config["layer_index"],
                ):
                    result["embeddings_log_path"] = config["embeddings_log_path"]
                    result["tool_call_prefix"] = config.get(
                        "tool_call_prefix",
                        "",
                    )
                    result["robustness_check"] = "train_subset"
                    result["train_fraction"] = train_fraction
                    result["train_examples_count"] = len(sampled_records)
                    result["subset_seed"] = subset_seed
                    result["vector_cosine_to_full"] = round(
                        cosine_to_full,
                        4,
                    )
                    results_file.write(
                        json.dumps(
                            obj=result,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                results_file.flush()

        noise_seed = config["noise_seed"]
        noisy_split_items = build_noisy_split_items(
            split_items=split_items,
            noise_seed=noise_seed,
        )
        for result in run_split(
            samples=noisy_split_items,
            model=model,
            tokenizer=tokenizer,
            condition=f"val_prompt_typo_seed{noise_seed}",
            condition_prompt=config["condition_prompt"],
            max_steps=config["max_steps"],
            steering_strength=config["steering_strength"],
            steering_vector=full_steering_vector,
            layer_index=config["layer_index"],
        ):
            result["embeddings_log_path"] = config["embeddings_log_path"]
            result["tool_call_prefix"] = config.get(
                "tool_call_prefix",
                "",
            )
            result["robustness_check"] = "prompt_typo"
            result["train_fraction"] = 1.0
            result["train_examples_count"] = len(all_train_records)
            result["noise_seed"] = noise_seed
            result["vector_cosine_to_full"] = 1.0
            results_file.write(
                json.dumps(
                    obj=result,
                    ensure_ascii=False,
                )
                + "\n"
            )
        results_file.flush()


if __name__ == "__main__":
    main()

"""Create a Markdown report from matched CPU and CUDA benchmark results."""

import argparse
import json
from pathlib import Path


def compare(root: Path) -> str:
    pairs = {}
    for path in sorted(root.glob("benchmark-*/benchmark.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        training = result["training"]
        device = training["device"]
        if device not in ("cpu", "cuda") or result["device"].split(":")[0] != device:
            raise ValueError(f"Beklenen cihazla ölçülen cihaz eşleşmiyor. {path}")
        key = training["board_size"], tuple(training["hidden_sizes"]), training["batch_size"]
        pair = pairs.setdefault(key, {})
        if device in pair:
            raise ValueError(f"Aynı konfigürasyon ve cihaz için birden fazla ölçüm var. {path}")
        pair[device] = result, path

    if not pairs:
        raise ValueError("Karşılaştırılacak benchmark bulunamadı.")

    lines = [
        "# Masked DQN CPU ve CUDA benchmark",
        "",
        "| Tahta | Gizli katmanlar | Batch | Cihaz | Medyan süre (s) | Atış/s | Optimizer adımı/s | RAM (MiB) | CUDA VRAM (MiB) | Ham ölçüm |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    comparisons = []
    details = []
    for (board, sizes, batch), pair in sorted(pairs.items()):
        if set(pair) != {"cpu", "cuda"}:
            raise ValueError(f"{board} {sizes} batch {batch} için CPU ve CUDA sonuçları gerekiyor.")
        cpu, cuda = (pair[device][0] for device in ("cpu", "cuda"))
        cpu_config = {key: value for key, value in cpu["training"].items() if key != "device"}
        cuda_config = {key: value for key, value in cuda["training"].items() if key != "device"}
        if (cpu_config != cuda_config or cpu["threads"] != cuda["threads"]
                or cpu["warmup_env_steps"] != cuda["warmup_env_steps"]
                or len(cpu["repeats"]) != len(cuda["repeats"])
                or {row["env_steps"] for result in (cpu, cuda) for row in result["repeats"]}
                != {cpu_config["max_env_steps"]}):
            raise ValueError(f"{board} {sizes} batch {batch} için ölçüm koşulları eşit değil.")

        width = "/".join(map(str, sizes))
        for device in ("cpu", "cuda"):
            result, path = pair[device]
            vram = result["peak_torch_vram_bytes"]
            vram_mib = "—" if vram is None else f"{vram / 1024**2:.1f}"
            lines.append(
                f"| {board} | {width} | {batch} | {device.upper()} | {result['median_seconds']:.2f} | "
                f"{result['median_steps_per_second']:.1f} | {result['median_optimizer_steps_per_second']:.1f} | "
                f"{result['max_process_rss_kib'] / 1024:.1f} | {vram_mib} | "
                f"[JSON]({path.relative_to(root).as_posix()}) |"
            )
        faster, slower = sorted((cpu, cuda), key=lambda result: result["median_seconds"])
        ratio = slower["median_seconds"] / faster["median_seconds"]
        device = faster["device"].split(":")[0].upper()
        comparisons.append(f"- {board}, {width}, batch {batch} için {device} medyan hız oranı {ratio:.2f}×.")
        details.append(
            f"- {board}, {width}, batch {batch} için {cpu['warmup_env_steps']} ısınma, "
            f"tekrar başına {cpu_config['max_env_steps']} ölçüm adımı, {len(cpu['repeats'])} tekrar ve "
            f"{cpu['threads']} thread. LR {cpu_config['learning_rate']}, hedef ağ aralığı "
            f"{cpu_config['target_sync_interval']} ve seed {cpu_config['seed']}."
        )
    return "\n".join([
        *lines, "", "## Cihaz karşılaştırması", "", *comparisons, "",
        "## Ölçüm koşulları", "", *details, "",
        "RAM, süreçte görülen en yüksek RSS değeridir. CUDA VRAM, PyTorch tensörlerinin en yüksek bellek kullanımıdır.",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the benchmark run directories.")
    args = parser.parse_args()
    try:
        report = compare(args.root)
        with (args.root / "comparison.md").open("x", encoding="utf-8") as output:
            output.write(report)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(args.root / "comparison.md")


if __name__ == "__main__":
    main()

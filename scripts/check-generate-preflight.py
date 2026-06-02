from __future__ import annotations

from cosmos_mlx.inference import GenerateOptions, generate_image


def main() -> int:
    events: list[dict] = []
    try:
        generate_image(
            GenerateOptions(
                model_path="models/cosmos3-super-q8",
                prompt="A clean robotics laboratory with a metallic robot arm.",
                output="/private/tmp/cosmos3-preflight.png",
                height=720,
                width=1280,
                steps=2,
                guidance=4.0,
                seed=123,
                preflight_only=True,
            ),
            events.append,
        )
    except RuntimeError as exc:
        assert "Generation preflight completed" in str(exc)
    else:
        raise AssertionError("generate_image should stop before final image generation")

    stages = [event.get("stage") for event in events if event.get("type") == "progress"]
    assert "load" in stages
    assert "model" in stages
    assert "prompt" in stages
    assert "latents" in stages
    assert "vae" in stages
    assert "scheduler" in stages
    assert "patchify" in stages
    assert "projection" in stages
    assert "denoise_probe" in stages
    projection = next(event for event in events if event.get("stage") == "projection")
    assert "timestep=995" in projection["message"]
    assert "layers=1" in projection["message"]
    assert "und=(1, 2, 5120)" in projection["message"]
    assert "gen=(1, 2, 5120)" in projection["message"]
    assert "pred_patch=(1, 2, 192)" in projection["message"]
    scheduler = next(event for event in events if event.get("stage") == "scheduler")
    assert "steps=2" in scheduler["message"]
    assert "t0=995" in scheduler["message"]
    assert "sigma0=0.995025" in scheduler["message"]
    vae = next(event for event in events if event.get("stage") == "vae")
    assert "latents=(1, 48, 1, 45, 80)" in vae["message"]
    assert "raw_decoded=(1, 12, 1, 360, 640)" in vae["message"]
    assert "decoded=(1, 3, 1, 720, 1280)" in vae["message"]
    denoise = next(event for event in events if event.get("stage") == "denoise_probe")
    assert "patch_tokens=(1, 2, 192)" in denoise["message"]
    assert "updated=(1, 2, 192)" in denoise["message"]
    assert "scheduler_step=1" in denoise["message"]
    print("generate preflight checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

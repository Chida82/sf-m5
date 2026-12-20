# Directional Steering

Directional steering is a runtime activation edit for DS4. A steering file is a
flat `f32` matrix with one normalized hidden-width direction per normal
transformer layer. During inference, sf-m5 can apply the edit after attention
outputs, FFN outputs, or both:

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

Positive scale removes the represented direction. Negative scale amplifies it.
With no steering file or zero scales, sf-m5 follows the normal inference path.

In this child the Mistral 5 Metal graph does not apply the edit: a steering
file is accepted and the output is unchanged (see the top-level README).

## Runtime Options

```text
--dir-steering-file FILE   load one f32 direction per normal model layer
--dir-steering-ffn F       apply steering after FFN outputs; default is 1 when a file is provided
--dir-steering-attn F      apply steering after attention outputs; default is 0
```

The FFN output is usually the best first target because it is late enough in
each layer to represent behavior, style, and topic signals. Attention steering
is available for experiments, but it can be more fragile.

## Starting a reply

Both `--inject` and `--dir-steering-fade` are specific to the `sf-m5` CLI.
`sf-m5-server` accepts the vector and a constant FFN strength.

- **Opening.** `--inject TEXT` starts every reply with your text. With
  `--think` it starts the reasoning. With `--nothink` it starts the visible
  answer. You can use it alone or with `--prefix-file`, which supplies
  complete earlier turns.
- **Fade.** `--dir-steering-fade N` starts each reply at the selected strength
  and reduces it linearly to zero over N generated tokens. For instance, a
  strength of 0.6 and a fade of 3 give 0.6, 0.4, 0.2, then zero. Generated
  reasoning tokens count. The supplied opening is part of prefill, so it
  uses full strength and consumes none of the fade. Omit the option for
  constant steering.
- **During a chat.** `/steer` shows the strength. `/steer 0` turns steering
  off and `/steer 0.65` sets it to 0.65. Cached tokens stay as
  they were. The supplied opening still applies even with steering off.

Speculative decoding can resume once the fade reaches zero. The same
fade schedule applies to `--dump-logprobs` and `--perplexity-file`.

## Evaluating Scales

Use the sweep helper to test several strengths on a fixed prompt set:

```sh
python3 dir-steering/tools/run_sweep.py \
  --ds4 ./sf-m5 \
  --model mistral5.gguf \
  --direction dir-steering/out/direction.f32 \
  --prompts dir-steering/examples/eval_prompts.txt \
  --scales "-1,-0.5,0,0.5,1,2" \
  --tokens 180 \
  --nothink
```

Start with FFN scales between `-1` and `2`. If the model becomes repetitive,
ignores the prompt, or starts losing factual content, the scale is too strong.

## Building Directions

The extractor compares two prompt sets:

- `good-file`: target prompts for the direction you want to represent.
- `bad-file`: contrast prompts that should be separated from the target.

It captures DS4 activations from the same local GPU graph used for inference,
averages target minus contrast, normalizes one vector per layer, and writes both
metadata JSON and the runtime `.f32` file.

Concept removal:

1. Put concept-heavy prompts in `good-file`.
2. Put neutral prompts in `bad-file`.
3. Run with a positive FFN scale.

Concept amplification:

1. Put desired concept prompts in `good-file`.
2. Put neutral prompts in `bad-file`.
3. Run with a negative FFN scale.

Style control:

1. Put prompts for the target style in `good-file`.
2. Put contrasting style prompts in `bad-file`.
3. Use negative scale to amplify the target style, positive scale to reduce it.

The method is not a fine-tune. It is a low-rank runtime edit, so it works best
for coarse behavior, topic, or style directions that are consistently present in
the activation captures.

# Samples

Made with the [ComfyUI nodes](https://github.com/alisson-anjos/MAGI-2-ComfyUI). Picture and sound come from the model in one run, so turn the sound on.

## 1280×720 in 6 steps

QTIP 2-bit with the [6-step LoRA](DISTILL_LORAS.md), RTX 5090.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_720p_6_steps.mp4"><img src="assets/samples/granny_720p.jpg" width="100%" alt="Play granny_720p_6_steps.mp4" /></a>
</p>

<details>
<summary>Prompt</summary>

```text
Comedy, cinematic, photorealistic, one continuous tracking shot. On a bright sunny seaside promenade, a cheerful elderly woman with short silver hair, a yellow raincoat and big round sunglasses rides a skateboard quickly toward the camera, arms stretched out for balance, while a small white dog runs beside her with its ears flapping. She laughs, wobbles, regains her balance and gives a proud thumbs up. Pale blue sky, white railings, calm sea, crisp natural colors. Skateboard wheels rolling, seagulls, the dog barking twice, her laugh. No music.
```

</details>

## 1280×720 with the smallest file

QTIP-1.5-Mix (105 GiB) with the [6-step LoRA](DISTILL_LORAS.md), 8 steps, RTX 5090.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/lab_720p_qtip15_mix_8_steps.mp4"><img src="assets/samples/lab_720p.jpg" width="100%" alt="Play lab_720p_qtip15_mix_8_steps.mp4" /></a>
</p>

## QTIP 2-bit next to W4A8

Same prompt and seed, 640×352, 16 steps. QTIP 2-bit is half the size of W4A8.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fox_w4a8_vs_qtip2.mp4"><img src="assets/samples/fox_w4a8_vs_qtip2.jpg" width="100%" alt="Play fox_w4a8_vs_qtip2.mp4" /></a><br />
      Red fox in the snow
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fh_w4a8_vs_qtip2.mp4"><img src="assets/samples/fh_w4a8_vs_qtip2.jpg" width="100%" alt="Play fh_w4a8_vs_qtip2.mp4" /></a><br />
      Barista: face and hands
    </td>
  </tr>
</table>

## People and animals from your own pictures

The pictures on the left went into the workflow [`r2v_low_vram.json`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/r2v_low_vram.json). 640×352, 8 seconds, 16 steps, W4A8.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_grandpa_trex_side_by_side.mp4"><img src="assets/samples/r2v_grandpa.jpg" width="100%" alt="Play r2v_grandpa_trex_side_by_side.mp4" /></a><br />
      One picture
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_grandma_cat_spaceship_side_by_side.mp4"><img src="assets/samples/r2v_grandma.jpg" width="100%" alt="Play r2v_grandma_cat_spaceship_side_by_side.mp4" /></a><br />
      Two pictures
    </td>
  </tr>
</table>

<details>
<summary>Prompts</summary>

```text
In a sunny cozy kitchen, ref_1 calmly stirs a steaming pot of stew on the stove until a glowing blue interdimensional portal rips open right outside the kitchen window and a colossal photorealistic T-Rex pokes its huge scaly head inside, roaring loudly for food. Completely unfazed and annoyed, ref_1 turns around, bonks the T-Rex lightly on the nose with his wooden spoon, and shouts firmly in a clear humorous voice: 'Hey! Dinner is not ready yet! Wait outside!' The giant T-Rex whimpers awkwardly and pulls back. Dynamic handheld 35mm cinema camera, natural sunlit kitchen lighting, crisp details, clear realistic spoken English voice, deep dinosaur roar and whimper, sizzling pot, stereo audio. No background music.
```

```text
Inside a chaotic neon-lit sci-fi spaceship bridge with flashing red alarms and sparking control panels, ref_1 frantically points at a giant glowing red self-destruct button on the console while shouting in a panicked clear voice: 'Do NOT touch that button! We will blow up the whole galaxy!' Sitting calmly right beside the console, ref_2 maintains unbroken deadpan eye contact with ref_1, slowly raises one tiny suited paw, and deliberately presses the big red button anyway. Alarms go wild, confetti and harmless sparks burst from the ceiling as ref_1 stares in utter disbelief. Cinematic 35mm live-action comedy lighting, crisp details, clear realistic spoken English voice, loud sci-fi klaxon alarms, mechanical button click, pop of confetti and sparks in stereo audio. No background music.
```

</details>

## Ten videos in one run

One prompt with ten seeds, 640×352, 5 seconds, 16 steps, W4A8. All ten took 48.5 minutes together, with 28 GB of VRAM.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_00.mp4"><img src="assets/samples/batch10/t2v_battle10_00.jpg" width="100%" alt="Play batch10/t2v_battle10_00.mp4" /></a><br />
      Seed 100
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_01.mp4"><img src="assets/samples/batch10/t2v_battle10_01.jpg" width="100%" alt="Play batch10/t2v_battle10_01.mp4" /></a><br />
      Seed 101
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_02.mp4"><img src="assets/samples/batch10/t2v_battle10_02.jpg" width="100%" alt="Play batch10/t2v_battle10_02.mp4" /></a><br />
      Seed 102
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4"><img src="assets/samples/batch10/t2v_battle10_03.jpg" width="100%" alt="Play batch10/t2v_battle10_03.mp4" /></a><br />
      Seed 103
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_04.mp4"><img src="assets/samples/batch10/t2v_battle10_04.jpg" width="100%" alt="Play batch10/t2v_battle10_04.mp4" /></a><br />
      Seed 104
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_05.mp4"><img src="assets/samples/batch10/t2v_battle10_05.jpg" width="100%" alt="Play batch10/t2v_battle10_05.mp4" /></a><br />
      Seed 105
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_06.mp4"><img src="assets/samples/batch10/t2v_battle10_06.jpg" width="100%" alt="Play batch10/t2v_battle10_06.mp4" /></a><br />
      Seed 106
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4"><img src="assets/samples/batch10/t2v_battle10_07.jpg" width="100%" alt="Play batch10/t2v_battle10_07.mp4" /></a><br />
      Seed 107
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_08.mp4"><img src="assets/samples/batch10/t2v_battle10_08.jpg" width="100%" alt="Play batch10/t2v_battle10_08.mp4" /></a><br />
      Seed 108
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4"><img src="assets/samples/batch10/t2v_battle10_09.jpg" width="100%" alt="Play batch10/t2v_battle10_09.mp4" /></a><br />
      Seed 109
    </td>
  </tr>
</table>

<details>
<summary>Prompt</summary>

```text
A ferocious battle at night in a rain-drenched rocky canyon between a battle-scarred medieval warrior woman without a helmet wielding a glowing ember-forged greatsword and a colossal obsidian-scaled dragon-like beast with jagged horns and glowing molten veins. As the colossal creature lunges forward smashing wet boulders with sparks and rainwater exploding into the air, the warrior looks up in close-up and shouts defiantly in a fierce clear voice: 'Stand your ground! It ends tonight!' before leaping aside and slashing across the monster's flank in a shower of golden embers. Dynamic handheld 35mm cinema camera, lightning flashes illuminating rain streaks and steam. Clear realistic spoken English voice, thunderous guttural creature roars, clashing steel, shattering stone, and pouring rain in stereo audio. No background music.
```

</details>

Times and memory for other sizes are in the [benchmarks](docs/BENCHMARKS.md).

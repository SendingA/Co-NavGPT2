#!/usr/bin/env python3
"""Two image-sensitivity checks using only generated, non-private toy diagrams."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm.codex_client import call_worker, decide, image_data_url

PROMPT = ('The attached image is a synthetic diagram with two robots, two frontiers '
          'and two chair labels. Assign each robot to the nearest shown frontier '
          'in image-plane Euclidean distance. Use the frontier IDs written in this '
          'image. Return robot_0, robot_1 and a short reason. Use only this image.')


def main():
    from PIL import Image, ImageDraw, ImageFont
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--model', default=None)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype('DejaVuSans.ttf', 24)
    cases = []
    for index, names in enumerate([('F0', 'F1'), ('F1', 'F0')]):
        image = Image.new('RGB', (640, 360), 'white')
        draw = ImageDraw.Draw(image)
        for x, robot, frontier in [(120, 'robot 0', names[0]), (520, 'robot 1', names[1])]:
            draw.rectangle((x - 45, 30, x + 45, 80), fill=(70, 180, 255))
            draw.text((x - 35, 40), 'chair', fill='black', font=font)
            draw.ellipse((x - 12, 145, x + 12, 169), fill='red')
            draw.text((x + 15, 143), frontier, fill='black', font=font)
            draw.ellipse((x - 16, 264, x + 16, 296), fill='black')
            draw.text((x - 45, 308), robot, fill='black', font=font)
        filename = args.output / f'synthetic_{index}.png'
        image.save(filename)
        cases.append({'image': filename.name, 'sha256': hashlib.sha256(filename.read_bytes()).hexdigest(),
                      'expected': {'robot_0': names[0], 'robot_1': names[1]}})
    (args.output / 'prompt.txt').write_text(PROMPT + '\n')
    manifest = {'input_provenance': 'Generated geometric toy diagrams only; no project scenes, observations or private prompt files read.',
                'cases': cases, 'model_calls_completed': 0, 'status': 'prepared'}
    save = lambda: (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    if args.prepare_only:
        return
    doctor = call_worker(doctor=True, timeout=args.timeout)
    model = args.model or doctor['model_requested']
    manifest['runtime'] = doctor
    manifest['status'] = 'in_progress'
    save()
    for index, case in enumerate(cases):
        print(f'Starting synthetic image {index}', flush=True)
        result = decide(prompt=PROMPT, images=[image_data_url(args.output / case['image'])],
                        num_agents=2, frontier_ids=['F0', 'F1'], model=model, timeout=args.timeout)
        result['matches_expected'] = all(result['decision'][k] == v for k, v in case['expected'].items())
        (args.output / f'result_{index}.json').write_text(json.dumps(result, indent=2) + '\n')
        manifest['model_calls_completed'] += 1
        save()
        print(json.dumps({'case': index, 'decision': result['decision'], 'matches_expected': result['matches_expected']}), flush=True)
        if not result['matches_expected']:
            manifest['status'] = 'failed_image_sensitivity'
            save()
            raise RuntimeError('Synthetic image sensitivity check failed')
    manifest['status'] = 'passed'
    save()


if __name__ == '__main__':
    main()

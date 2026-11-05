"""Prepare source pages and validate direct GPT experiment answers, without API calls.

This separate experimental workflow does not claim compliance with the Qwen/ECS
competition requirements and does not alter the official cloud pipeline.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from table_solver.answers import normalize_answer, validate_answer
from table_solver.data import load_questions
from table_solver.runtime import atomic_json


def prepare(data_dir, output):
    import pymupdf
    from PIL import Image, ImageOps

    questions = load_questions(data_dir)
    groups = defaultdict(list)
    for question in questions:
        groups[Path(question['resolved_file']).name].append(question)
    documents = []
    for name, items in sorted(groups.items()):
        source = Path(items[0]['resolved_file'])
        folder = output / 'documents' / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'questions.json', items)
        pages = []
        text_pages = []
        if source.suffix.lower() == '.pdf':
            with pymupdf.open(source) as document:
                for index, page in enumerate(document):
                    target = folder / f'page-{index + 1}.png'
                    if not target.exists():
                        page.get_pixmap(dpi=160, alpha=False).save(target)
                    pages.append(str(target.resolve()))
                    text_pages.append(page.get_text(sort=True))
            atomic_json(folder / 'text.json', text_pages)
        else:
            target = folder / 'page-1.png'
            if not target.exists():
                with Image.open(source) as original:
                    picture = ImageOps.exif_transpose(original).convert('RGBA')
                    white = Image.new('RGBA', picture.size, 'white')
                    white.alpha_composite(picture)
                    white.convert('RGB').save(target)
            pages.append(str(target.resolve()))
        documents.append({'file': name, 'folder': str(folder.resolve()),
                          'ids': [q['id'] for q in items], 'pages': pages,
                          'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    atomic_json(output / 'source_manifest.json', {
        'method': 'GPT direct visual experiment in Codex',
        'competition_eligibility': 'not established; differs from Qwen/ECS requirements',
        'questions': len(questions), 'documents': documents})
    print(json.dumps({'questions': len(questions), 'documents': len(documents)}, ensure_ascii=False))


def collect(data_dir, output):
    questions = load_questions(data_dir)
    by_id = {q['id']: q for q in questions}
    answers, evidence, issues = {}, {}, []
    for path in sorted((output / 'answers').glob('*.json')):
        content = json.loads(path.read_text(encoding='utf-8'), parse_float=Decimal)
        for identifier, value in content['answers'].items():
            if identifier not in by_id or identifier in answers:
                raise ValueError(f'Unexpected or duplicate ID {identifier} in {path.name}')
            normalization_error = None
            try:
                normalized = normalize_answer(by_id[identifier], value)
            except ValueError as error:
                # Preserve reviewed source values when a format tag conflicts
                # with the question; keep the conflict visible in the report.
                normalized = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                normalization_error = str(error)
            answers[identifier] = normalized
            errors = validate_answer(by_id[identifier], normalized)
            if normalization_error and not errors:
                errors.append(normalization_error)
            if errors:
                issues.append({'id': identifier, 'errors': errors})
            evidence[identifier] = content.get('evidence', {}).get(identifier, '')
    missing = [q['id'] for q in questions if q['id'] not in answers]
    report = {'questions': len(questions), 'answered': len(answers), 'missing': missing,
              'issues': issues, 'valid': not missing and not issues,
              'method': 'GPT direct visual experiment in Codex', 'official_score': None}
    atomic_json(output / 'validation.json', report)
    atomic_json(output / 'combined.json', {'rows': [[q['id'], answers.get(q['id'], '')] for q in questions],
                                          'evidence': evidence, 'validation': report})
    print(json.dumps(report, ensure_ascii=False))
    return int(not report['valid'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'collect'))
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'multimodal_table_recognition')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'gpt-direct')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'answers').mkdir(exist_ok=True)
    if args.command == 'prepare':
        prepare(args.data_dir, args.output_dir)
        return 0
    return collect(args.data_dir, args.output_dir)


if __name__ == '__main__':
    raise SystemExit(main())

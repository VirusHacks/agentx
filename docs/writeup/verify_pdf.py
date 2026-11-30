"""Validate the three-page PDF and render every page for visual inspection."""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / 'docs/AgentX-Technical-Writeup.pdf'
RENDER = ROOT / 'tmp/pdfs'
RENDER.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open(PDF)
assert len(doc) == 3, f'Expected 3 pages; found {len(doc)}'
required = [
    ['Runtime architecture', '45.25', '99.96%', 'finish()'],
    ['Better accuracy', '151 / 300', '898 / 900', 'Figure 2', 'Figure 3'],
    ['Models used', 'Qwen3-4B', 'Validation and operating limits', 'Reproduce', 'Evidence key', 'Figure 4'],
]
pages = []
for i, page in enumerate(doc):
    assert abs(page.rect.width - 595.276) < 1 and abs(page.rect.height - 841.890) < 1
    text = page.get_text()
    for phrase in required[i]:
        assert phrase in text, (i + 1, phrase)
    assert any(link.get('uri') == 'https://github.com/VirusHacks/agentx' for link in page.get_links()), f'Missing repository link on page {i+1}'
    assert '\ufffd' not in text and '\u25a0' not in text, f'Unexpected glyph on page {i+1}'
    images = page.get_images(full=True)
    assert len(images) == [1, 2, 1][i], f'Unexpected figure count on page {i+1}'
    for entry in images:
        image_rects = page.get_image_rects(entry[0])
        for rect in image_rects:
            dpi = min(entry[2] / rect.width * 72, entry[3] / rect.height * 72)
            # Native isometric illustration: ~234 dpi; measured plots: >=280 dpi.
            assert dpi >= (230 if i == 0 else 280), (i+1, dpi)
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line['spans']:
                x0, y0, x1, y1 = span['bbox']
                assert x0 >= 35 and x1 <= page.rect.width - 35, (i+1, span['text'], span['bbox'])
                assert y0 >= 20 and y1 <= page.rect.height - 15, (i+1, span['text'], span['bbox'])
    target = RENDER / f'agentx-page-{i+1}.png'
    page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(target)
    pages.append({'page': i+1, 'characters': len(text), 'render': str(target.relative_to(ROOT))})
result = {'file': str(PDF.relative_to(ROOT)), 'pages': pages, 'bytes': PDF.stat().st_size,
          'checks': ['3 A4 pages', 'required sections present', 'clickable repository link on every page', 'text within margins', 'no replacement glyphs',
                     'architecture embedded at >= 230 dpi; three plot panels at >= 280 dpi'],
          'visual_review': 'Inspect the three rendered PNGs; automated bounds checks do not replace visual review.'}
(ROOT / 'docs/writeup/verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))

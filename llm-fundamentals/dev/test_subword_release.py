"""Small fixtures for the portable summary-tree collection."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import subword_index as index
import subword_release as release


class Collection(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tag = 'exp/00257'
        self.reference = '1'*40
        self.folder = self.root/'llm-fundamentals'/'exp_00257'
        self.panel = self.folder/'001_corpus'
        self.panel.mkdir(parents=True)
        self.checks = self.folder/'checks-F257'
        self.checks.mkdir()
        (self.checks/'remote.log').write_text(self.reference+'\trefs/tags/'+self.tag+'\n')
        for name in ('verified.json', 'setup.json', 'scores.json'):
            (self.panel/name).write_bytes(b'{"test": true}')
        (self.checks/'source.sha256').write_text('manifest')
        self.report = 'llm-fundamentals/00257-subword-corpus/README.md'

    def read(self):
        with patch.object(release, 'check_output', return_value=self.reference), \
                patch.object(release, 'tag_files', return_value=[(self.report,b'# Study')]) as source:
            files, studies = release.collect(self.root,257)
            source.assert_called_once_with(self.tag,'manifest')
        return files, studies

    def test_evidence(self):
        import json
        code = b'print(1)'
        h = sha256(code).hexdigest()
        setup = json.dumps(dict(code=dict(reader=h))).encode()
        f = 'llm-fundamentals/dev/reader.py'
        data = {'study/setup.json':setup,f:code}
        rows = {285:dict(path='study',result=dict(setup=sha256(setup).hexdigest()))}
        self.assertEqual(release.evidence(rows,data),1)
        data[f] = b'print(2)'
        with self.assertRaisesRegex(ValueError,'reader'):
            release.evidence(rows,data)
        data['study/setup.json'] += b' '
        with self.assertRaisesRegex(ValueError,'changed setup'):
            release.evidence(rows,data)

    def test_findings(self):
        narrative = """# Study

[Explore the results](index.html)

Compare [F259] against [F321].

## A result

[Open](/home/user/data/research/2026-12-30-subword/names.html)

## Reproduce

[F259]: llm-fundamentals/00259-subword-slots/README.md
[F321]: llm-fundamentals/00321-subword-repeat/README.md
"""
        page = index.findings(narrative)
        self.assertIn(b'href="reports.html#f321"',page)
        self.assertIn(b'href="reports.html#f259"',page)
        self.assertIn(b'href="names.html"',page)
        self.assertNotIn(b'/home/user/',page)
        with self.assertRaisesRegex(ValueError,'unknown study link'):
            index.findings(narrative.replace('names.html)','names.html) [oops](missing.html)'))

    def test_record(self):
        files, studies = self.read()
        record = studies[257]
        self.assertEqual(files[record['report']], b'# Study')
        self.assertEqual(record['commit'],self.reference)
        body = files[record['path']+'/verified.json']
        self.assertEqual(sha256(body).hexdigest(),record['digest'])
        self.assertIn(record['digest'].encode(),files[release.LABEL+'/experiments.tsv'])

    def test_tag_changed(self):
        self.reference = '2'*40
        with self.assertRaisesRegex(ValueError, 'wrong tag'):
            self.read()

    def test_failed_replay(self):
        (self.panel/'scores.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'failed replay'):
            self.read()

    def test_ambiguous_folder(self):
        (self.folder/'001_other').mkdir()
        with self.assertRaisesRegex(ValueError, 'one evidence'):
            self.read()

    def test_paths(self):
        for name in ('../bad','a/b/../c','/root.txt','a//b','a\\b','one\ntwo'):
            with self.subTest(name=name),self.assertRaises(ValueError):
                release.put({},name,b'')
        files = {}
        release.put(files,'file',b'one')
        release.put(files,'file',b'one')
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            release.put(files,'file',b'two')

    def test_fragment_target(self):
        pages = {'a/index.html':b'<a href="depth.html#storage">Storage</a>',
                 'a/depth.html':b'<div id="storage">Sizes</div>'}
        release.validate(pages)
        pages['a/index.html'] = b'<a href="index.html#storage">Storage</a>'
        with self.assertRaisesRegex(ValueError,'missing fragment'):
            release.validate(pages)

    def test_links(self):
        release.validate({'a/i.html':b'<a href="#example"></a><a href="../x%20y#z">X</a>',
                          'x y':b''})
        for url in ('/a','//example.com','https://example.com','file:///home','%2E%2E/name'):
            with self.subTest(url=url),self.assertRaises(ValueError):
                release.validate({'i.html':f'<a href="{url}">bad</a>'.encode()})

    def test_markdown(self):
        files, studies = self.read()
        files[self.report] = (b'# Passage <script>bad()</script>\n\n'
                              b'[the\narchives](Makefile)\n\n'
                              b'[other](../00257-subword-corpus/README.md)\n\n'
                              b'[outside](https://example.com)\n\n| a | b |\n|---|---|\n|1|2|\n')
        body = index.reports(studies,files)
        self.assertIn(b'href="#f257"',body)
        self.assertIn(b'<table>',body)
        self.assertNotIn(b'example.com',body)
        self.assertNotIn(b'href="Makefile"',body)
        self.assertIn(b'archives',body)
        self.assertNotIn(b'<script>bad()',body)

    def test_manifest(self):
        files, _ = self.read()
        path = self.root/'study.zip'
        release.package(files,path)
        with ZipFile(path) as archive:
            manifest = archive.read('SHA256SUMS').decode().splitlines()
            self.assertEqual(len(manifest)+1,len(archive.namelist()))
            for row in manifest:
                digest, name = row.split('  ',1)
                self.assertEqual(digest,sha256(archive.read(name)).hexdigest())

    def test_return_to_index(self):
        for text in (b'<html><body class="test"><main>', b'<html><main>'):
            page = release.back(text)
            self.assertEqual(page.count(b'<body'),1)
            self.assertTrue(page.index(b'<body') < page.index(b'index.html') < page.index(b'<main>'))


if __name__ == '__main__':
    unittest.main()

"""Check that changed working copies and malformed manifests cannot replace tagged code."""
from hashlib import sha256
from pathlib import Path
from subprocess import check_call
from tempfile import TemporaryDirectory
import unittest

from fold_release import tag_files


class TestSources(unittest.TestCase):
    def test_tag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = 'llm-fundamentals/dev/example.py'
            source = root/path
            source.parent.mkdir(parents=True)
            source.write_bytes(b'original\n')
            manifest = f'{sha256(source.read_bytes()).hexdigest()}  {path}'
            def git(*args):
                check_call(['git', *args], cwd=root)
            git('init','-q')
            git('add',path)
            git('-c','user.name=test','-c','user.email=test@example.invalid','-c','commit.gpgSign=false',
                'commit','-qm','example')
            source.write_bytes(b'edited\n')
            self.assertEqual(list(tag_files('HEAD',manifest,root)), [(path,b'original\n')])
            for altered in ('0'*64+manifest[64:], manifest.replace('example','missing'),
                            manifest.replace('dev/','../'), manifest+'\n'+manifest):
                with self.assertRaises(ValueError):
                    list(tag_files('HEAD',altered,root))


if __name__=='__main__':
    unittest.main()

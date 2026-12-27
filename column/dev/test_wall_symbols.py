"""Channel isolation, timing, local learning and negative controls."""

from itertools import product
import unittest

import wall_symbols as ws


class CommunicationTests(unittest.TestCase):
    def test_only_sender_sees_fresh_wall_bits(self):
        events = []

        class Speaker:
            def send(self, x, learn):
                events.append(('send', x, learn))
                return 3

        class Listener:
            def restore(self, message):
                events.append(('restore', message))
                return (0, 1)

            def move(self, message, command):
                events.append(('move', message, command))
                return 1

            def learn(self, message, command, truth, moved):
                events.append(('teach', message, command, truth, moved))

        result = ws.lesson(Speaker(), Listener(), True, ws.board((1, 0, 0, 1), (1, 0)), 0)
        self.assertEqual(result, (3, False, False))
        self.assertEqual(events, [('send', (1, 0, 0), True), ('restore', 3), ('move', 3, 0),
                                  ('teach', 3, 0, (1, 0), 0)])

    def test_no_logits_or_excess_symbols(self):
        receiver = ws.Receiver(2)
        for bad in (-1, 2, 0.0, (1,), (0, 1), True):
            with self.assertRaises(ValueError):
                receiver.restore(bad)
        with self.assertRaises(ValueError):
            receiver.learn(None, 0, (0, 0), 1)

    def test_same_local_inputs_on_new_layouts(self):
        self.assertTrue(set(ws.TRAIN).isdisjoint(ws.HELD))
        self.assertEqual(len(set(ws.TRAIN) | set(ws.HELD)), 16)
        for wide in (False, True):
            def inputs(layouts):
                return sorted(ws.crop(ws.board(l, w), wide) for l, w in product(layouts, ws.BITS))
            self.assertEqual(inputs(ws.TRAIN), inputs(ws.HELD))
            for walls in ws.BITS:
                for layout in ws.HELD:
                    self.assertEqual(ws.crop(ws.board(layout, walls), wide),
                                     walls+((layout[1],) if wide else ()))

    def test_competition_recruitment_and_updates(self):
        sender = ws.Sender(2)
        with self.assertRaises(ValueError):
            sender.send((0, 1))
        codes = [sender.send(w, True) for w in ((1, 1), (1, 1), (0, 0), (0, 1))]
        self.assertEqual(codes, [0, 0, 1, 0])
        self.assertEqual(sender.sums, [[2, 3], [0, 0]])
        self.assertEqual(sender.send((1, 0)), 1)
        self.assertEqual(sender.visits, [3, 1])

    def test_receiver_uses_separate_votes(self):
        receiver = ws.Receiver(2)
        receiver.learn(1, 1, (1, 1), 0)
        self.assertEqual(receiver.restore(1), (1, 1))
        self.assertEqual(receiver.move(1, 0), 1)  # Unseen command still predicts a move
        self.assertEqual(receiver.move(1, 1), 0)
        self.assertEqual(receiver.restore(0), (0, 0))
        receiver.learn(0, 1, (0, 0), 1)
        self.assertEqual(receiver.restore(None), (0, 0))
        self.assertEqual(receiver.move(None, 1), 1)

    def test_noncommunicating_controls(self):
        sender, receiver = ws.Sender(2), ws.Receiver(2)
        sender.send((0, 0), learn=True)
        result = ws.evaluate(sender, receiver, False)
        for values in result['scores'].values():
            self.assertEqual(2*values['moves'], values['n'])
            self.assertEqual(4*values['pair'], values['n'])
            self.assertEqual(values['flips'], 0)
        self.assertFalse(ws.passes(2, result['scores']))


if __name__ == '__main__':
    unittest.main()

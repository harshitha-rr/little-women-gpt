import unittest

import torch

from model import GPT, GPTConfig


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GPT(GPTConfig(vocab_size=20, block_size=16)).eval()

    def test_cannot_see_the_future(self):
        a = torch.randint(20, (1, 16))
        b = a.clone()
        b[0, 10:] = (b[0, 10:] + 1) % 20
        before, after = self.model(a)[0], self.model(b)[0]
        self.assertTrue(torch.allclose(before[:, :10], after[:, :10], atol=1e-5))
        self.assertFalse(torch.allclose(before[:, 10:], after[:, 10:], atol=1e-5))

    def test_can_write_past_its_context_length(self):
        out = self.model.generate(torch.zeros((1, 1), dtype=torch.long), 30)
        self.assertEqual(out.shape, (1, 31))

    def test_learns_a_simple_pattern(self):
        self.model.train()
        x = torch.arange(16).unsqueeze(0) % 4
        y = (x + 1) % 4
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        first = self.model(x, y)[1].item()
        for _ in range(50):
            loss = self.model(x, y)[1]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), first / 4)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 The TensorFlow Recommenders Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint-as: python3
"""Tests for loss layers."""

from absl.testing import parameterized

import numpy as np
import tensorflow as tf

from tensorflow_recommenders.layers import loss


class LossTest(tf.test.TestCase, parameterized.TestCase):
  """Loss layers tests."""

  @parameterized.parameters(42, 123, 8391, 12390, 1230)
  def test_hard_negative_mining(self, random_seed):
    """Test hard negative mining."""

    num_hard_negatives = 3
    # (num_queries, num_candidates)
    shape = (2, 20)
    rng = np.random.RandomState(random_seed)

    logits = rng.uniform(size=shape).astype(np.float32)
    labels = rng.permutation(np.eye(*shape).T).T.astype(np.float32)

    out_logits, out_labels = loss.HardNegativeMining(num_hard_negatives)(logits,
                                                                         labels)
    out_logits, out_labels = out_logits.numpy(), out_labels.numpy()

    self.assertEqual(out_logits.shape[-1], num_hard_negatives + 1)

    # Logits for positives are always returned.
    self.assertAllClose((out_logits * out_labels).sum(axis=1),
                        (logits * labels).sum(axis=1))

    # Set the logits for the labels to be highest to ignore
    # the effect of labels.
    logits = logits + labels * 1000.0

    out_logits, out_labels = loss.HardNegativeMining(num_hard_negatives)(logits,
                                                                         labels)
    out_logits, out_labels = out_logits.numpy(), out_labels.numpy()

    # Highest K logits are always returned.
    self.assertAllClose(
        np.sort(logits, axis=1)[:, -num_hard_negatives - 1:],
        np.sort(out_logits))

  @parameterized.parameters(42, 123, 8391, 12390, 1230)
  def test_remove_accidental_hits(self, random_seed):

    # (num_queries, num_candidates)
    shape = (2, 4)
    rng = np.random.RandomState(random_seed)

    logits = rng.uniform(size=shape).astype(np.float32)
    labels = rng.permutation(np.eye(*shape).T).T.astype(np.float32)
    candidate_ids = rng.randint(0, 3, size=shape[-1])

    out_logits = loss.RemoveAccidentalHits()(
        labels, logits, candidate_ids).numpy()

    # Logits of labels are unchanged.
    self.assertAllClose((out_logits * labels).sum(axis=1),
                        (logits * labels).sum(axis=1))

    for row_idx in range(shape[0]):

      row_positive_idx = np.argmax(labels[row_idx])
      positive_candidate_id = candidate_ids[row_positive_idx]

      for col_idx in range(shape[1]):

        same_candidate_as_positive = (
            positive_candidate_id == candidate_ids[col_idx])
        is_positive = col_idx == row_positive_idx

        if same_candidate_as_positive and not is_positive:
          # We zeroed the logits.
          self.assertAllClose(out_logits[row_idx, col_idx],
                              logits[row_idx, col_idx] + loss.MIN_FLOAT)
        else:
          # We left the logits unchanged.
          self.assertAllClose(out_logits[row_idx, col_idx], logits[row_idx,
                                                                   col_idx])


class LossFloat16Test(tf.test.TestCase):
  """Loss layers keep float16 logits finite."""

  def setUp(self):
    super().setUp()
    self._policy = tf.keras.mixed_precision.global_policy()
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

  def tearDown(self):
    tf.keras.mixed_precision.set_global_policy(self._policy)
    super().tearDown()

  def test_remove_accidental_hits_float16(self):
    labels = tf.eye(3, 4)
    logits = tf.constant(
        [[1.0, 2.0, 0.5, 0.1], [0.3, 1.5, 0.2, 0.9], [0.4, 0.6, 2.2, 0.7]],
        dtype=tf.float16)
    # Columns 0 and 2 share id "a", so they are accidental hits for each
    # other in rows 0 and 2.
    candidate_ids = tf.constant(["a", "b", "a", "d"])

    out_logits = loss.RemoveAccidentalHits()(
        labels, logits, candidate_ids).numpy()

    self.assertFalse(np.isnan(out_logits).any())
    self.assertLess(out_logits[0, 2], -100.0)
    self.assertLess(out_logits[2, 0], -100.0)
    unchanged = np.ones((3, 4), dtype=bool)
    unchanged[0, 2] = unchanged[2, 0] = False
    self.assertAllClose(out_logits[unchanged], logits.numpy()[unchanged])

  def test_hard_negative_mining_float16(self):
    labels = tf.eye(2, 5)
    logits = tf.constant(
        [[0.1, 0.9, 0.3, 0.8, 0.2], [0.7, 0.4, 0.6, 0.1, 0.5]],
        dtype=tf.float16)

    out_logits, out_labels = loss.HardNegativeMining(2)(logits, labels)

    self.assertFalse(np.isnan(out_logits.numpy()).any())
    self.assertAllClose(np.sort(out_logits.numpy(), axis=1),
                        [[0.1, 0.8, 0.9], [0.4, 0.6, 0.7]], atol=1e-3)
    self.assertAllClose(out_labels.numpy().sum(axis=1), [1.0, 1.0])


class SamplingProbabilityCorrectionTest(
    tf.test.TestCase, parameterized.TestCase):
  """Loss layers tests."""

  @parameterized.parameters(42, 123, 8391, 12390, 1230)
  def test_sampling_probability_correction(self, random_seed):
    """Test sampling probability correction."""

    # (num_queries, num_candidates)
    shape = (10, 20)
    rng = np.random.RandomState(random_seed)

    logits = rng.uniform(size=shape).astype(np.float32)
    probs = rng.uniform(size=shape[1]).astype(np.float32)

    corrected_logits = loss.SamplingProbablityCorrection()(logits, probs)
    corrected_logits = corrected_logits.numpy()

    np.testing.assert_array_less(logits, corrected_logits)

    # set some of the probabilities to 0
    probs_with_zeros = probs * rng.choice([0., 1.], size=probs.shape)

    corrected_logits_with_zeros = loss.SamplingProbablityCorrection()(
        logits, probs_with_zeros)
    corrected_logits_with_zeros = corrected_logits_with_zeros.numpy()

    np.testing.assert_array_less(logits, corrected_logits_with_zeros)


if __name__ == "__main__":
  tf.test.main()

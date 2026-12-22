//! Closest-pair lookup for agglomerative clustering.

/// Pairwise cluster distances with the closest later cluster cached per cluster.
///
/// Rescanning every pair before each merge is cubic in the number of clusters.
/// Here a merge only rescans the clusters whose cached neighbour it changed.
/// Equal distances resolve to the pair with the lowest indices.
pub(crate) struct ClosestPairs<T> {
    /// `distances[left][right - left - 1]` for `left < right`.
    distances: Vec<Vec<T>>,
    /// Closest live cluster after each cluster, with its distance.
    closest: Vec<Option<(T, usize)>>,
    live: Vec<bool>,
}

impl<T: Copy + PartialOrd> ClosestPairs<T> {
    /// Builds the lookup; `distance` is called once for every `left < right`.
    pub(crate) fn new(count: usize, mut distance: impl FnMut(usize, usize) -> T) -> Self {
        let distances = (0..count)
            .map(|left| {
                ((left + 1)..count)
                    .map(|right| distance(left, right))
                    .collect()
            })
            .collect();
        let mut pairs = Self {
            distances,
            closest: vec![None; count],
            live: vec![true; count],
        };
        for cluster in 0..count {
            pairs.rescan(cluster);
        }
        pairs
    }

    /// Clusters that have not been merged into another one.
    pub(crate) fn live(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.live.len()).filter(|cluster| self.live[*cluster])
    }

    pub(crate) fn distance(&self, first: usize, second: usize) -> T {
        let (left, right) = (first.min(second), first.max(second));
        self.distances[left][right - left - 1]
    }

    /// Closest live pair as `(distance, left, right)` with `left < right`.
    pub(crate) fn closest(&self) -> Option<(T, usize, usize)> {
        let mut best: Option<(T, usize, usize)> = None;
        for left in self.live() {
            if let Some((distance, right)) = self.closest[left] {
                if best.is_none_or(|(current, _, _)| distance < current) {
                    best = Some((distance, left, right));
                }
            }
        }
        best
    }

    /// Merges `right` into `left < right`. `distance` returns the merged
    /// cluster's distance to each other live cluster.
    pub(crate) fn merge(
        &mut self,
        left: usize,
        right: usize,
        mut distance: impl FnMut(&Self, usize) -> T,
    ) {
        self.live[right] = false;
        for other in 0..self.live.len() {
            if other == left || !self.live[other] {
                continue;
            }
            let merged = distance(self, other);
            let (row, column) = (left.min(other), left.max(other));
            self.distances[row][column - row - 1] = merged;
        }
        self.rescan(left);
        for other in 0..right {
            if other == left || !self.live[other] {
                continue;
            }
            match self.closest[other] {
                Some((_, neighbour)) if neighbour == left || neighbour == right => {
                    self.rescan(other);
                }
                Some((current, neighbour)) if other < left => {
                    let merged = self.distance(other, left);
                    if merged < current || (merged == current && left < neighbour) {
                        self.closest[other] = Some((merged, left));
                    }
                }
                _ => {}
            }
        }
    }

    fn rescan(&mut self, cluster: usize) {
        let mut best: Option<(T, usize)> = None;
        for (offset, distance) in self.distances[cluster].iter().enumerate() {
            let other = cluster + 1 + offset;
            if self.live[other] && best.is_none_or(|(current, _)| *distance < current) {
                best = Some((*distance, other));
            }
        }
        self.closest[cluster] = best;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Average-linkage merges from rescanning every live pair.
    fn exhaustive_merges(mut distances: Vec<Vec<f32>>) -> Vec<(f32, usize, usize)> {
        let count = distances.len();
        let mut live = vec![true; count];
        let mut merges = Vec::new();
        loop {
            let mut best: Option<(f32, usize, usize)> = None;
            for left in (0..count).filter(|index| live[*index]) {
                for right in ((left + 1)..count).filter(|index| live[*index]) {
                    if best.is_none_or(|(current, _, _)| distances[left][right] < current) {
                        best = Some((distances[left][right], left, right));
                    }
                }
            }
            let Some((distance, left, right)) = best else {
                return merges;
            };
            merges.push((distance, left, right));
            live[right] = false;
            for other in 0..count {
                let merged = (distances[left][other] + distances[right][other]) / 2.0;
                distances[left][other] = merged;
                distances[other][left] = merged;
            }
        }
    }

    #[test]
    fn merges_match_an_exhaustive_pair_scan() {
        let mut state = 7_u32;
        for count in [0, 1, 2, 3, 10, 40] {
            // Few levels produce many ties; many levels produce none.
            for levels in [2, 5, 1_000_000] {
                let mut distances = vec![vec![0.0_f32; count]; count];
                for left in 0..count {
                    for right in (left + 1)..count {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let distance = ((state >> 8) % levels) as f32;
                        distances[left][right] = distance;
                        distances[right][left] = distance;
                    }
                }
                let mut pairs = ClosestPairs::new(count, |left, right| distances[left][right]);
                let mut merges = Vec::new();
                while let Some((distance, left, right)) = pairs.closest() {
                    merges.push((distance, left, right));
                    pairs.merge(left, right, |pairs, other| {
                        (pairs.distance(left, other) + pairs.distance(right, other)) / 2.0
                    });
                }
                assert_eq!(
                    merges,
                    exhaustive_merges(distances),
                    "{count} clusters, {levels} levels"
                );
            }
        }
    }
}

# Plain 3D U-Net evaluation results

The five original evaluation exports cover seeds 44–48. Each ZIP includes
training histories, configuration and split records, evaluation metrics for
LiTS and 3DIRCADb with and without TTA, lesion-size summaries, efficiency
measurements and report figures. These exports do not contain model weights.

The primary comparison uses Stage 2 full-volume inference without TTA,
20 LiTS test patients and 19 external cases after excluding the documented
duplicate. The exports also retain the 20-case external sensitivity results.
See ../../five_seed_comparison/ for consolidated metrics across all four models.

The original research exports include dataset case identifiers and lesion
coordinates. Follow the source datasets' terms when reusing their contents.
Some individual lesion hit flags disagree with aggregate recall. Reconcile
these before making individual-lesion claims.

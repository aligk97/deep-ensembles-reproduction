# Baseline density sensitivity

Equal-weight average of the three seed densities. Positive contrasts indicate faster AT modal movement. The primary 48-bin histogram uses the lower edge. KDE uses 2049 nodes on [0, ln(10)], linear mass assignment and Gaussian convolution with a six-sigma cutoff. Reflection mirrors both boundaries. Uncorrected estimates are displayed on support with their original normalization. Bandwidth uses each seed’s sample standard deviation and a one-grid-step floor for degeneracy. Histogram ties and grid ties select the leftmost maximum. Aggregate medians pool equal-sized samples.

               setting   shift13   shift35   shift15
               hist128 -0.629613  0.629613  0.000000
                hist24 -0.575646  0.671587  0.095941
                hist48 -0.623617 -0.047971 -0.671587
                hist96 -0.623617  0.623617  0.000000
       reflected Scott -0.656597  0.691450  0.034854
  reflected Scott x0.5 -0.646478  0.646478  0.000000
    reflected Scott x2  0.087696 -0.094442 -0.006746
   reflected Silverman -0.657721  0.691450  0.033729
     uncorrected Scott  0.039351 -0.023610  0.015740
uncorrected Scott x0.5  0.031481 -0.022486  0.008994
  uncorrected Scott x2  0.050594 -0.094442 -0.043848
 uncorrected Silverman  0.039351 -0.025859  0.013492

Settings yielding faster AT movement on NotMNIST: hist24, reflected Scott, reflected Silverman, uncorrected Scott, uncorrected Scott x0.5, uncorrected Silverman. Zero means equal displacement under that estimator. Per-seed shifts and the mode of the average density are tabulated separately.

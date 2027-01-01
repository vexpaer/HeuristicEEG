# Learning notebook | development data only

## Generation 0–2 (protocol-v1)

Fold 0, train 20 / validation 3 (S02, S05, S09). No test access. The best single operator, remote-referenced motor asymmetry quantiles (r_burst), scores 136/180. Pairing m_burst with l_burst gives 146/180. Group-centered LDA with l/m/r burst quantiles reaches 147/180 (80%, 66.7%, 98.3%). The random winner gets 139/180. The optimizer sees validation mistakes, so these are optimistic scores. Baseline subtraction is fragile here (l_erd 40% versus l_level 72.8%). The pre-marker voltage-only probe reaches 64.4%, so avoid interpreting results as exclusively motor. There is no trial index feature.

## First intervention

Training signed lateral log-power differences (RMI positive sign) are most negative at 12 and 13 Hz and show a second trough at 23 Hz, stronger at posterior central pairs. Validation errors concentrate on S05 (20/33 misses). Hypothesis: remove broad background using flanking bands and posterior spatial contrasts. R1 evaluates 39 descendants including cue-sensitive controls. Posterior subtraction and isolated spectral curvature do not beat the parent. Adding a bounded bipolar curvature statistic gives 148/180, S05 still 40/60. No evidence yet of a rescue.

## Second intervention

Pool bounded votes, persistence, covariation and recovery instead of treating magnitude as equally reliable across subjects. R2 evaluates 32. Sign pooling alone reaches 149/180. Adding a bipolar active versus post-window difference to R1-33 gives 154/180 (51,45,58), 2232 B. Possible cost: depends on the end of the epoch. Rebound and cue-transition responses are confounded.

## Third intervention and stop

R3 evaluates 32 including compact sign rules, early versus late and sustained terms. R3-16 ties at 154/180 with larger payload and lower AUROC. Lock R2-17 by the common tie break. Supplemental comparisons use only fold 0 with the original budget explicitly excluded. Preserve R1-33, R2-17 and masked R2-17 to isolate recovery. Never use this result to modify protocol-v1 or its other folds.

## Future work (new data required)

Test if subject-level rhythm calibration estimated on a separate localizer improves weak lateralization. Test a cue-independent paradigm and separated days. Replicate whether the bounded recovery signal helps on genuinely new subjects. Run more independent search seeds. Do not select a program by these final outcomes.


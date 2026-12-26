# Traceability of the numbers of the article

Written when the article is typeset. One line per measured value printed in the article, in order of first use: its key in `values.json`, the printed value and the script that computes it.

| Key | Printed value | Source |
|---|---|---|
| `both.p5.lo` | 11 | e13_independent.py on the raw E13 files |
| `both.p5.hi` | 20 | e13_independent.py on the raw E13 files |
| `h12.p5.pct` | 95 | e13_independent.py on the raw E13 files |
| `x.qwen.ratio.gumbel` | 13.6 | e13_independent.py on the raw E13 files |
| `x.olmo.ratio.gumbel` | 14.6 | e13_independent.py on the raw E13 files |
| `x.qwen.ratio.ssg_0.2` | 4.3 | e13_independent.py on the raw E13 files |
| `x.olmo.ratio.ssg_0.2` | 5.4 | e13_independent.py on the raw E13 files |
| `fr.n` | 1,200 | price_example.py (numerical example, no model) |
| `fr.maxratio` | 1.4 | price_example.py (numerical example, no model) |
| `fr.share` | 99.8 | price_example.py (numerical example, no model) |
| `fr.share.mean` | 83 | check_statements.py (numerical checks, no model) |
| `thr.noise.us` | 62 | frozen E13 analysis (summary_e13.json) |
| `thr.target.ms` | 31 | frozen E13 analysis (summary_e13.json) |
| `fr.cop.2` | 2.2 | price_example.py (numerical example, no model) |
| `fr.cop.5` | 5.7 | price_example.py (numerical example, no model) |
| `n.TP` | 300 | e13_independent.py on the raw E13 files |
| `n.OL` | 300 | e13_independent.py on the raw E13 files |
| `n.FP` | 64 | e13_independent.py on the raw E13 files |
| `n.ID` | 100 | e13_independent.py on the raw E13 files |
| `x.qwen.n` | 300 | e13_independent.py on the raw E13 files |
| `x.qwen.maxrounds` | 65,536 | e13_independent.py on the raw E13 files |
| `xe.qwen.fallback` | 26 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xe.olmo.fallback` | 14 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `e9tpr.10.d1.32` | 3.93 | e9_independent.py on the raw E9 files |
| `e9.10.d1.32.ssg0.5` | 8.7 | e9_independent.py on the raw E9 files |
| `e9ci.10.d1.32.ssg0.5` | [8.1, 9.4] | e9_independent.py on the raw E9 files |
| `e9.10.d1.32.ssg0.2` | 10.9 | e9_independent.py on the raw E9 files |
| `e9ci.10.d1.32.ssg0.2` | [10.1, 11.7] | e9_independent.py on the raw E9 files |
| `e9.10.d1.32.full` | 11.4 | e9_independent.py on the raw E9 files |
| `e9ci.10.d1.32.full` | [10.6, 12.2] | e9_independent.py on the raw E9 files |
| `e9kept.10.d1.ssg0.5` | 0.77 | e9_independent.py on the raw E9 files |
| `e9kept.10.d1.ssg0.2` | 0.96 | e9_independent.py on the raw E9 files |
| `tpr.A10.d1.32.none` | 3.91 | e13_independent.py on the raw E13 files |
| `g.A10.d1.32.ssg0.5` | 10.1 | e13_independent.py on the raw E13 files |
| `gci.A10.d1.32.ssg0.5` | [9.5, 10.8] | e13_independent.py on the raw E13 files |
| `g.A10.d1.32.ssg0.2` | 12.9 | e13_independent.py on the raw E13 files |
| `gci.A10.d1.32.ssg0.2` | [12.2, 13.6] | e13_independent.py on the raw E13 files |
| `g.A10.d1.32.full` | 13.4 | e13_independent.py on the raw E13 files |
| `gci.A10.d1.32.full` | [12.6, 14.1] | e13_independent.py on the raw E13 files |
| `kept.A10.d1.ssg0.5` | 0.75 | e13_independent.py on the raw E13 files |
| `kept.A10.d1.ssg0.2` | 0.96 | e13_independent.py on the raw E13 files |
| `e9tpr.10.d2.32` | 4.47 | e9_independent.py on the raw E9 files |
| `e9.10.d2.32.ssg0.5` | 13.3 | e9_independent.py on the raw E9 files |
| `e9ci.10.d2.32.ssg0.5` | [12.5, 14.2] | e9_independent.py on the raw E9 files |
| `e9.10.d2.32.ssg0.2` | 17.1 | e9_independent.py on the raw E9 files |
| `e9ci.10.d2.32.ssg0.2` | [16.2, 18.1] | e9_independent.py on the raw E9 files |
| `e9.10.d2.32.full` | 17.8 | e9_independent.py on the raw E9 files |
| `e9ci.10.d2.32.full` | [16.8, 18.8] | e9_independent.py on the raw E9 files |
| `e9kept.10.d2.ssg0.5` | 0.75 | e9_independent.py on the raw E9 files |
| `e9kept.10.d2.ssg0.2` | 0.96 | e9_independent.py on the raw E9 files |
| `tpr.A10.d2.32.none` | 4.47 | e13_independent.py on the raw E13 files |
| `g.A10.d2.32.ssg0.5` | 15.1 | e13_independent.py on the raw E13 files |
| `gci.A10.d2.32.ssg0.5` | [14.2, 15.9] | e13_independent.py on the raw E13 files |
| `g.A10.d2.32.ssg0.2` | 19.7 | e13_independent.py on the raw E13 files |
| `gci.A10.d2.32.ssg0.2` | [18.7, 20.7] | e13_independent.py on the raw E13 files |
| `g.A10.d2.32.full` | 20.3 | e13_independent.py on the raw E13 files |
| `gci.A10.d2.32.full` | [19.3, 21.3] | e13_independent.py on the raw E13 files |
| `kept.A10.d2.ssg0.5` | 0.74 | e13_independent.py on the raw E13 files |
| `kept.A10.d2.ssg0.2` | 0.96 | e13_independent.py on the raw E13 files |
| `tpr.OL.od.32.none` | 3.84 | e13_independent.py on the raw E13 files |
| `g.OL.od.32.ssg0.5` | 14.2 | e13_independent.py on the raw E13 files |
| `gci.OL.od.32.ssg0.5` | [13.2, 15.2] | e13_independent.py on the raw E13 files |
| `g.OL.od.32.ssg0.2` | 18.6 | e13_independent.py on the raw E13 files |
| `gci.OL.od.32.ssg0.2` | [17.5, 19.8] | e13_independent.py on the raw E13 files |
| `g.OL.od.32.full` | 19.6 | e13_independent.py on the raw E13 files |
| `gci.OL.od.32.full` | [18.4, 20.8] | e13_independent.py on the raw E13 files |
| `kept.OL.od.ssg0.5` | 0.73 | e13_independent.py on the raw E13 files |
| `kept.OL.od.ssg0.2` | 0.95 | e13_independent.py on the raw E13 files |
| `e9tpr.07.d1.32` | 4.31 | e9_independent.py on the raw E9 files |
| `e9.07.d1.32.ssg0.5` | 3.9 | e9_independent.py on the raw E9 files |
| `e9ci.07.d1.32.ssg0.5` | [3.4, 4.4] | e9_independent.py on the raw E9 files |
| `e9.07.d1.32.ssg0.2` | 5.2 | e9_independent.py on the raw E9 files |
| `e9ci.07.d1.32.ssg0.2` | [4.7, 5.8] | e9_independent.py on the raw E9 files |
| `e9.07.d1.32.full` | 5.2 | e9_independent.py on the raw E9 files |
| `e9ci.07.d1.32.full` | [4.7, 5.8] | e9_independent.py on the raw E9 files |
| `e9kept.07.d1.ssg0.5` | 0.74 | e9_independent.py on the raw E9 files |
| `e9kept.07.d1.ssg0.2` | 0.97 | e9_independent.py on the raw E9 files |
| `tpr.A07.d1.32.none` | 4.31 | e13_independent.py on the raw E13 files |
| `g.A07.d1.32.ssg0.5` | 5.7 | e13_independent.py on the raw E13 files |
| `gci.A07.d1.32.ssg0.5` | [5.1, 6.2] | e13_independent.py on the raw E13 files |
| `g.A07.d1.32.ssg0.2` | 6.6 | e13_independent.py on the raw E13 files |
| `gci.A07.d1.32.ssg0.2` | [6.1, 7.2] | e13_independent.py on the raw E13 files |
| `g.A07.d1.32.full` | 7.0 | e13_independent.py on the raw E13 files |
| `gci.A07.d1.32.full` | [6.4, 7.5] | e13_independent.py on the raw E13 files |
| `kept.A07.d1.ssg0.5` | 0.78 | e13_independent.py on the raw E13 files |
| `kept.A07.d1.ssg0.2` | 0.96 | e13_independent.py on the raw E13 files |
| `e9tpr.07.d2.32` | 5.07 | e9_independent.py on the raw E9 files |
| `e9.07.d2.32.ssg0.5` | 6.4 | e9_independent.py on the raw E9 files |
| `e9ci.07.d2.32.ssg0.5` | [5.8, 7.1] | e9_independent.py on the raw E9 files |
| `e9.07.d2.32.ssg0.2` | 8.2 | e9_independent.py on the raw E9 files |
| `e9ci.07.d2.32.ssg0.2` | [7.5, 8.9] | e9_independent.py on the raw E9 files |
| `e9.07.d2.32.full` | 8.6 | e9_independent.py on the raw E9 files |
| `e9ci.07.d2.32.full` | [7.9, 9.3] | e9_independent.py on the raw E9 files |
| `e9kept.07.d2.ssg0.5` | 0.76 | e9_independent.py on the raw E9 files |
| `e9kept.07.d2.ssg0.2` | 0.96 | e9_independent.py on the raw E9 files |
| `tpr.A07.d2.32.none` | 5.05 | e13_independent.py on the raw E13 files |
| `g.A07.d2.32.ssg0.5` | 7.9 | e13_independent.py on the raw E13 files |
| `gci.A07.d2.32.ssg0.5` | [7.2, 8.6] | e13_independent.py on the raw E13 files |
| `g.A07.d2.32.ssg0.2` | 10.3 | e13_independent.py on the raw E13 files |
| `gci.A07.d2.32.ssg0.2` | [9.6, 11.0] | e13_independent.py on the raw E13 files |
| `g.A07.d2.32.full` | 11.0 | e13_independent.py on the raw E13 files |
| `gci.A07.d2.32.full` | [10.2, 11.7] | e13_independent.py on the raw E13 files |
| `kept.A07.d2.ssg0.5` | 0.74 | e13_independent.py on the raw E13 files |
| `kept.A07.d2.ssg0.2` | 0.95 | e13_independent.py on the raw E13 files |
| `tpr.TP.d1.32.none` | 4.10 | e13_independent.py on the raw E13 files |
| `g.TP.d1.32.ssg0.5` | 7.9 | e13_independent.py on the raw E13 files |
| `gci.TP.d1.32.ssg0.5` | [7.2, 8.6] | e13_independent.py on the raw E13 files |
| `g.TP.d1.32.ssg0.2` | 10.0 | e13_independent.py on the raw E13 files |
| `gci.TP.d1.32.ssg0.2` | [9.2, 10.8] | e13_independent.py on the raw E13 files |
| `g.TP.d1.32.full` | 10.5 | e13_independent.py on the raw E13 files |
| `gci.TP.d1.32.full` | [9.7, 11.3] | e13_independent.py on the raw E13 files |
| `kept.TP.d1.ssg0.5` | 0.76 | e13_independent.py on the raw E13 files |
| `kept.TP.d1.ssg0.2` | 0.95 | e13_independent.py on the raw E13 files |
| `tpr.TP.d2.32.none` | 4.71 | e13_independent.py on the raw E13 files |
| `g.TP.d2.32.ssg0.5` | 11.1 | e13_independent.py on the raw E13 files |
| `gci.TP.d2.32.ssg0.5` | [10.2, 12.1] | e13_independent.py on the raw E13 files |
| `g.TP.d2.32.ssg0.2` | 14.9 | e13_independent.py on the raw E13 files |
| `gci.TP.d2.32.ssg0.2` | [13.8, 15.9] | e13_independent.py on the raw E13 files |
| `g.TP.d2.32.full` | 15.3 | e13_independent.py on the raw E13 files |
| `gci.TP.d2.32.full` | [14.3, 16.4] | e13_independent.py on the raw E13 files |
| `kept.TP.d2.ssg0.5` | 0.71 | e13_independent.py on the raw E13 files |
| `kept.TP.d2.ssg0.2` | 0.95 | e13_independent.py on the raw E13 files |
| `tpr.ID.target.32.none` | 6.00 | e13_independent.py on the raw E13 files |
| `g.ID.target.32.ssg0.5` | 69.4 | e13_independent.py on the raw E13 files |
| `gci.ID.target.32.ssg0.5` | [65.5, 73.7] | e13_independent.py on the raw E13 files |
| `g.ID.target.32.ssg0.2` | 178 | e13_independent.py on the raw E13 files |
| `gci.ID.target.32.ssg0.2` | [166, 191] | e13_independent.py on the raw E13 files |
| `g.ID.target.32.full` | 327 | e13_independent.py on the raw E13 files |
| `gci.ID.target.32.full` | [309, 346] | e13_independent.py on the raw E13 files |
| `kept.ID.target.ssg0.5` | 0.21 | e13_independent.py on the raw E13 files |
| `kept.ID.target.ssg0.2` | 0.53 | e13_independent.py on the raw E13 files |
| `id.exact` | 32 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `passes.A10.d2.32.ssg0.2` | 23.9 | e13_independent.py on the raw E13 files |
| `passes.A10.d2.32.none` | 28.6 | e13_independent.py on the raw E13 files |
| `faster.A10.d1.32.ssg0.2` | 91 | e13_independent.py on the raw E13 files |
| `faster.A10.d2.32.ssg0.2` | 96 | e13_independent.py on the raw E13 files |
| `both.p5.N1.lo` | 2 | e13_independent.py on the raw E13 files |
| `both.p5.N1.hi` | 4 | e13_independent.py on the raw E13 files |
| `both.p5.N8.lo` | 9 | e13_independent.py on the raw E13 files |
| `both.p5.N8.hi` | 15 | e13_independent.py on the raw E13 files |
| `rundiff.lo` | 1.4 | e13_independent.py on the raw E13 files |
| `rundiff.hi` | 2.6 | e13_independent.py on the raw E13 files |
| `ts.none64.10.lo` | 11 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `ts.none64.10.hi` | 13 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `ts.none64.07.lo` | 12 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `ts.none64.07.hi` | 14 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `both07.p5.lo` | 5 | e13_independent.py on the raw E13 files |
| `both07.p5.hi` | 10 | e13_independent.py on the raw E13 files |
| `ts.full32.07.lo` | 5 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `ts.full32.07.hi` | 11 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `both.p5.N64.lo` | 12 | e13_independent.py on the raw E13 files |
| `both.p5.N64.hi` | 21 | e13_independent.py on the raw E13 files |
| `ts.p5at64.07.lo` | 6 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `ts.p5at64.07.hi` | 11 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `terc.A10.d1.low` | 8.4 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `terc.A10.d1.high` | 15.7 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `terc.A10.d2.low` | 14.2 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `terc.A10.d2.high` | 23.5 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `terc.OL.od.low` | 15.3 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `terc.OL.od.high` | 22.3 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `pr.diff.lo` | 1 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `pr.diff.hi` | 4 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `h12.maxerr.new` | 0.014 | e13_independent.py on the raw E13 files |
| `h12.0.8.price` | 1.25 | e13_independent.py on the raw E13 files |
| `h12.0.65.price` | 1.54 | e13_independent.py on the raw E13 files |
| `h12.0.35.price` | 2.86 | e13_independent.py on the raw E13 files |
| `h12.0.1.price` | 10 | e13_independent.py on the raw E13 files |
| `h12.0.8.pred` | 0.360 | e13_independent.py on the raw E13 files |
| `h12.0.65.pred` | 0.578 | e13_independent.py on the raw E13 files |
| `h12.0.35.pred` | 0.878 | e13_independent.py on the raw E13 files |
| `h12.0.1.pred` | 0.990 | e13_independent.py on the raw E13 files |
| `h12.0.8.mean` | 0.346 | e13_independent.py on the raw E13 files |
| `h12.0.65.mean` | 0.573 | e13_independent.py on the raw E13 files |
| `h12.0.35.mean` | 0.870 | e13_independent.py on the raw E13 files |
| `h12.0.1.mean` | 0.992 | e13_independent.py on the raw E13 files |
| `exp.pass.lo` | 1.8 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `exp.pass.hi` | 2.1 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `h12.0.35.pct` | 87 | e13_independent.py on the raw E13 files |
| `h12.p10.more` | 4 | e13_independent.py on the raw E13 files |
| `x.qwen.rounds.private` | 27,356 | e13_independent.py on the raw E13 files |
| `xr.qwen.rci.private` | [12,634, 43,809] | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `x.olmo.rounds.private` | 8,178 | e13_independent.py on the raw E13 files |
| `xr.olmo.rci.private` | [4,765, 11,266] | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `h15.0.5.rel` | 10 | e13_independent.py on the raw E13 files |
| `h15.0.2.rel` | 26 | e13_independent.py on the raw E13 files |
| `h15.0.2.ci` | [0.71, 1.86] | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `x.qwen.slope.private` | -0.50 | e13_independent.py on the raw E13 files |
| `x.olmo.slope.private` | -0.48 | e13_independent.py on the raw E13 files |
| `x.qwen.slope.ssg_0.2` | -0.53 | e13_independent.py on the raw E13 files |
| `x.olmo.slope.ssg_0.2` | -0.52 | e13_independent.py on the raw E13 files |
| `x.qwen.slope.gumbel` | -1.00 | e13_independent.py on the raw E13 files |
| `sav.qwen.0.3.ssg_0.2` | 4.1 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.qwen.0.1.ssg_0.2` | 4.3 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.olmo.0.3.ssg_0.2` | 3.3 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.olmo.0.1.ssg_0.2` | 5.4 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.qwen.0.3.gumbel` | 4.4 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.qwen.0.1.gumbel` | 13.6 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.olmo.0.3.gumbel` | 4.7 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `sav.olmo.0.1.gumbel` | 14.6 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xr.qwen.er.ssg_0.2` | 5.1 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.olmo.er.ssg_0.2` | 6.2 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.qwen.er.ssg_0.1` | 10.0 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.olmo.er.ssg_0.1` | 11.6 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.qwen.er.gumbel` | 566 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.olmo.er.gumbel` | 1,975 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xe.qwen.nine.full` | 20.0 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xe.olmo.nine.full` | 222 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xe.qwen.nine.p5` | 3.8 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xe.olmo.nine.p5` | 5.1 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `xr.qwen.saving.ts_0.5` | 6.9 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `xr.olmo.saving.ts_0.5` | 9.2 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `h14.npos` | 128,000 | e13_independent.py on the raw E13 files |
| `h14.maxdev` | 0.4 | e13_independent.py on the raw E13 files |
| `x.qwen.ratio.ssg_0.5` | 2.5 | e13_independent.py on the raw E13 files |
| `x.qwen.ratioci.ssg_0.5` | [1.5, 3.0] | e13_independent.py on the raw E13 files |
| `x.olmo.ratio.ssg_0.5` | 2.3 | e13_independent.py on the raw E13 files |
| `x.olmo.ratioci.ssg_0.5` | [1.6, 2.7] | e13_independent.py on the raw E13 files |
| `x.qwen.ratioci.ssg_0.2` | [2.9, 6.0] | e13_independent.py on the raw E13 files |
| `x.olmo.ratioci.ssg_0.2` | [3.4, 6.6] | e13_independent.py on the raw E13 files |
| `x.qwen.ratio.ssg_0.1` | 8.3 | e13_independent.py on the raw E13 files |
| `x.qwen.ratioci.ssg_0.1` | [5.6, 10.4] | e13_independent.py on the raw E13 files |
| `x.olmo.ratio.ssg_0.1` | 8.6 | e13_independent.py on the raw E13 files |
| `x.olmo.ratioci.ssg_0.1` | [6.3, 10.2] | e13_independent.py on the raw E13 files |
| `x.qwen.ratio.ssg_0.05` | 11.4 | e13_independent.py on the raw E13 files |
| `x.qwen.ratioci.ssg_0.05` | [8.1, 15.4] | e13_independent.py on the raw E13 files |
| `x.olmo.ratio.ssg_0.05` | 13.8 | e13_independent.py on the raw E13 files |
| `x.olmo.ratioci.ssg_0.05` | [9.8, 16.0] | e13_independent.py on the raw E13 files |
| `x.qwen.ratioci.gumbel` | [8.8, 16.5] | e13_independent.py on the raw E13 files |
| `x.olmo.ratioci.gumbel` | [11.3, 17.9] | e13_independent.py on the raw E13 files |
| `onep.A10.d1|standard` | 65.6 | e13_independent.py on the raw E13 files |
| `onep.A10.d2|standard` | 73.8 | e13_independent.py on the raw E13 files |
| `onep.OL.od|standard` | 69.1 | e13_independent.py on the raw E13 files |
| `onep.A10.d1|none|k1` | 61.8 | e13_independent.py on the raw E13 files |
| `onep.A10.d2|none|k1` | 66.7 | e13_independent.py on the raw E13 files |
| `onep.OL.od|none|k1` | 60.9 | e13_independent.py on the raw E13 files |
| `onep.A10.d1|ssg0.2|k1` | 66.7 | e13_independent.py on the raw E13 files |
| `onep.A10.d2|ssg0.2|k1` | 73.1 | e13_independent.py on the raw E13 files |
| `onep.OL.od|ssg0.2|k1` | 67.7 | e13_independent.py on the raw E13 files |
| `onep.A10.d1|full|k1` | 66.7 | e13_independent.py on the raw E13 files |
| `onep.A10.d2|full|k1` | 73.3 | e13_independent.py on the raw E13 files |
| `onep.OL.od|full|k1` | 68.1 | e13_independent.py on the raw E13 files |
| `onep.A10.max_p` | 77.3 | e13_independent.py on the raw E13 files |
| `onep.OL.max_p` | 74.1 | e13_independent.py on the raw E13 files |
| `std.A10.d1.8.standard` | 2.94 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d1.16.standard` | 3.07 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.8.standard` | 3.67 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.16.standard` | 4.03 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.8.standard` | 3.29 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.16.standard` | 3.48 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d1.8.none` | 3.18 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d1.16.none` | 3.77 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.8.none` | 3.50 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.16.none` | 4.24 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.8.none` | 3.11 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.16.none` | 3.68 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d1.8.ssg0.2` | 3.43 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d1.16.ssg0.2` | 4.12 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.8.ssg0.2` | 3.93 | frozen E13 analysis (summary_e13.json) |
| `std.A10.d2.16.ssg0.2` | 4.87 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.8.ssg0.2` | 3.56 | frozen E13 analysis (summary_e13.json) |
| `std.OL.od.16.ssg0.2` | 4.28 | frozen E13 analysis (summary_e13.json) |
| `distrust.lo` | 4 | e13_independent.py on the raw E13 files |
| `distrust.hi` | 8 | e13_independent.py on the raw E13 files |
| `back.lo` | 5 | e13_independent.py on the raw E13 files |
| `back.hi` | 7 | e13_independent.py on the raw E13 files |
| `p5std.A10.d1` | 1.0 | e13_independent.py on the raw E13 files |
| `p5std.A10.d2` | 0.8 | e13_independent.py on the raw E13 files |
| `p5std.OL.od` | 1.4 | e13_independent.py on the raw E13 files |
| `p5std.A07.d1` | 0.4 | e13_independent.py on the raw E13 files |
| `p5std.A07.d2` | 1.2 | e13_independent.py on the raw E13 files |
| `e1.n` | 1,000 | check_v2_sharper.py on the confirmatory archive (E1) |
| `e1.d1.share` | 22.0 | check_v2_sharper.py on the confirmatory archive (E1) |
| `e1.d2.share` | 32.5 | check_v2_sharper.py on the confirmatory archive (E1) |
| `e1.d1.excess` | 0.118 | check_v2_sharper.py on the confirmatory archive (E1) |
| `e1.d2.excess` | 0.128 | check_v2_sharper.py on the confirmatory archive (E1) |
| `ceil.A10.ideal.ssg0.2` | 18 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `ceil.OL.ideal.ssg0.2` | 21 | v23_reanalysis.py on the raw E13 files (secondary, not registered) |
| `fp.abs` | 0.38 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `fp.max` | 1.07 | e13_independent.py on the raw E13 files |
| `fp.worst.ci` | [0.2, 2.0] | e13_independent.py on the raw E13 files |
| `tpr.ID.target.32.ssg0.5` | 10.16 | e13_independent.py on the raw E13 files |
| `tpr.ID.target.32.ssg0.2` | 16.67 | e13_independent.py on the raw E13 files |
| `tpr.ID.target.32.ssg0.1` | 21.09 | e13_independent.py on the raw E13 files |
| `bu.ncells` | 205 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `bu.max` | 0.32 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `bu.max.real` | 0.20 | v24_extra.py on the raw E13 files (secondary, not registered) |
| `thr.d1.50.gain` | 3.2 | frozen E13 analysis (summary_e13.json) |
| `thr.d1.50.ci` | [3.0, 3.5] | frozen E13 analysis (summary_e13.json) |
| `thr.d2.50.gain` | 3.8 | frozen E13 analysis (summary_e13.json) |
| `thr.d2.50.ci` | [3.5, 4.1] | frozen E13 analysis (summary_e13.json) |
| `thr.d1.100.gain` | 9.9 | frozen E13 analysis (summary_e13.json) |
| `thr.d2.100.gain` | 15.1 | frozen E13 analysis (summary_e13.json) |
| `thr.auto` | 31.9 | frozen E13 analysis (summary_e13.json) |
| `e8.qwen.n` | 200 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.qwen.seeded.0.05` | 1,882 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.qwen.seededci.0.05` | [972, 4,835] | analysis/recompute.py of the repository (E8, corrected) |
| `e8.olmo.seeded.0.05` | 918 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.olmo.seededci.0.05` | [648, 1,787] | analysis/recompute.py of the repository (E8, corrected) |
| `e8.olmo.private.0.05` | 23,907 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.qwen.red.0.05` | 17.4 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.qwen.redci.0.05` | [6.8, 30.8] | analysis/recompute.py of the repository (E8, corrected) |
| `e8.olmo.red.0.05` | 26.0 | analysis/recompute.py of the repository (E8, corrected) |
| `e8.olmo.redci.0.05` | [18.1, 34.4] | analysis/recompute.py of the repository (E8, corrected) |
| `pass.p5.lo` | 10 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `pass.p5.hi` | 16 | v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered) |
| `calr.A10.d1` | 0.66 | frozen E13 analysis (summary_e13.json) |
| `calr.A10.d2` | 0.78 | frozen E13 analysis (summary_e13.json) |

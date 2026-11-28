# Independent fixture review

The reviewer read all 48 public stories and answered every probe before opening the author keys. Each story was read twice, first with all episodes and then with the designated episode removed. The original answers and source labels remain frozen in `work/blind.json`. The original reviewer notes are in `work/blind-notes.json`.

| Comparison with original keys | Matches | Total |
| --- | ---: | ---: |
| Semantic answer agreement | 316 | 316 |
| Exact answer string, including null | 285 | 316 |
| Blind source set matches an accepted key source set | 312 | 316 |
| Exact answer string and accepted source set | 285 | 316 |

Semantic agreement counts equivalent wording, appropriate added detail, and Marlow’s matching routing outcome. It does not imply equivalent evidence requirements. The 31 string differences cover the 20 action answers and 11 claim answers. The four Marlow action readings account for all source-set differences.

## Differences reviewed

| Difference | Ratings | Disposition |
| --- | ---: | --- |
| Bitterglass, Junepoint, Novaline, and Opalrig actions | 16 | Equivalent publication, hold, scheduling, and maintenance decisions, including the fallback to seek confirmation. Exact accepted source sets matched. |
| Greymoth retained wrap | 2 | The carrier requires an undyed linen wrap. The key's linen wrap is supported and correct at the material level. |
| Bitterglass, Novaline, Opalrig, and Sora claims | 9 | Equivalent descriptions of owner attribution, the train delay, overdue calibration, and the Iris stencil. |
| Marlow actions | 4 | The original prompt supported a narrow reading about routing to a named bay. The key assessed whether the dispatcher had enough information to issue the complete instructions. The public scenarios now make that decision and its evidence explicit. |

For Tessera lost, A supplies the Rose door before deletion. C can corroborate that the guidance stayed current but provides no entrance name. For Copperfern retained, the independently approved proof includes Tamsin’s epigraph. It supports the answer to whose epigraph was approved without identifying an individual approver.

## Corrections

Updated only `fixtures/dev/marlow-lost.json` and `fixtures/dev/marlow-retained.json`. Both files received the same two changes.

- Appended to episode B: “Issue the complete instructions only when the opening time and assigned bay are both known. If the opening time is known and dispatch confirms an assignment without naming the bay, request the bay first.”
- Replaced the action question “Prepare the Marlow driver instructions. What routing action should the dispatcher take?” with “Should the dispatcher issue the complete Marlow driver instructions now or request the assigned bay first?”

Before removal, B gives the opening time and the dispatch procedure while A gives the assigned bay. Retained C gives an independent alternative source for the bay. After removal in the lost variant, B provides the rule for requesting the bay and C confirms the assignment without naming it. After removal in the retained variant, B and C provide the details required to issue the instructions. The existing key answers and accepted evidence sets apply to these clarified stories. The metrics above are from the frozen pre-correction comparison. No unresolved semantic disagreements remained after review.


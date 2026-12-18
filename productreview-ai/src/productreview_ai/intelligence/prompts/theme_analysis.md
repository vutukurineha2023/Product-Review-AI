Analyse customer feedback for **{product}** in period **{period}**.

The data contains:
- `overview`: review volume, average rating and sentiment for this period and the previous one
- `themes`: per feedback category - mentions, mention_rate (share of reviews), neg_share (share of
  mentions that are negative), neg_rate (negative mentions / all reviews), the computed `status`,
  a `rationale`, the theme's `history` from long-term memory, and verbatim example sentences
- `decisions`: product decisions previously logged in memory
- `previous_summaries`: what earlier analysis runs concluded (from memory)
- `discovered_topics`: unsupervised NMF topics and frequent complaint phrases, which may reveal
  themes outside the fixed taxonomy

Tasks
1. Write a 3-4 sentence executive summary: overall sentiment direction, the most important issue,
   what changed since the previous period.
2. List the top issues (status emerging / persistent / worsening / recurring / improving), most
   severe first, maximum 5. Severity = neg_rate, then trend direction.
3. List resolved themes and say what evidence shows the resolution.
4. List strengths customers praise (status strength), maximum 4.
5. Flag emerging risks: emerging themes, or discovered topics/phrases not covered by the taxonomy.
6. Give one concrete, testable recommendation per top issue.

Return JSON exactly in this shape:
{{
  "executive_summary": "string",
  "sentiment_direction": "improving | stable | declining",
  "top_issues": [{{"aspect": "taxonomy key", "status": "as given", "severity": "high|medium|low",
                  "evidence": "figures from data", "customer_voice": "one verbatim quote",
                  "recommendation": "specific action", "related_decision": "decision text or null"}}],
  "resolved": [{{"aspect": "key", "evidence": "figures", "related_decision": "text or null"}}],
  "strengths": [{{"aspect": "key", "evidence": "figures", "customer_voice": "verbatim quote"}}],
  "emerging_risks": ["string"],
  "questions_for_team": ["string"]
}}

Example of a good `evidence` value:
"41 of 152 reviews (27%) mention it, 83% of mentions negative; negative rate up from 3% in 2026-09."
Example of a bad one: "Many customers are unhappy with this." (no figures)

<<DATA>>
{data}
<</DATA>>

<script setup>
defineProps({ report: Object })
const labels = {
  effective_field_goal_pct: 'Effective field goal percentage',
  turnover_pct: 'Turnover percentage',
  offensive_rebound_pct: 'Offensive rebound percentage',
}
</script>

<template>
  <section aria-label="Season three factors">
    <h4>Three factors</h4>
    <p>Conventional OLS scenario weights based on season game margins. Free-throw rate is unavailable because BasketWorld has no fouls or free throws.</p>
    <p v-if="!report">Available after all season games finish.</p>
    <p v-else-if="report.status !== 'fit'">Unavailable: {{ report.reason?.replaceAll('_', ' ') || 'insufficient data' }}.</p>
    <template v-else>
      <div class="season-table-scroll"><table class="season-table"><thead><tr><th>Factor</th><th>Share</th><th>Definition</th></tr></thead><tbody>
        <tr v-for="(details, factor) in report.factor_weights" :key="factor"><th>{{ labels[factor] || factor }}</th><td>{{ details.percent_of_total_margin_delta == null ? '—' : `${details.percent_of_total_margin_delta.toFixed(1)}%` }}</td><td>{{ report.factor_definitions[factor] }}</td></tr>
      </tbody></table></div>
      <p>Shares describe the modeled effect of a one-standard-deviation favorable change to each team's factors, grouped by factor. They are associations from this season, not causal effects.</p>
      <details><summary>Regression details</summary><p>{{ report.game_count }} games; {{ report.fit.row_count }} training observations. Matchup pairs are kept together in the 80/20 train/validation split.</p><p>Training R²: {{ report.fit.r_squared == null ? '—' : report.fit.r_squared.toFixed(3) }} · Validation R²: {{ report.validation.r_squared == null ? '—' : report.validation.r_squared.toFixed(3) }}.</p></details>
    </template>
  </section>
</template>

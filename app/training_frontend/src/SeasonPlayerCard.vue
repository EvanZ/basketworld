<script setup>
defineProps({player:Object, roster:Object, descriptors:{type:Array,default:()=>[]}, rating:Object, ratingReason:String})
const signed = v => v == null ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(2)}`
const isProbability = skill => skill.minimum === 0 && skill.maximum === 1
function value(player, skill) {
  const v=player.skills?.[skill.key]
  if(v == null || !Number.isFinite(v)) return '—'
  return isProbability(skill) ? `${(100*v).toFixed(1)}%` : v.toFixed(3)
}
</script>
<template>
  <section class="season-player-card" :aria-label="`${player.name} player card`">
    <header><strong>{{player.name}}</strong><span v-if="roster">{{roster.name}}<template v-if="roster.members.find(m=>m.player_id===player.id)?.jersey_number != null"> · #{{roster.members.find(m=>m.player_id===player.id).jersey_number}}</template></span></header>
    <div v-if="rating" class="player-rating"><strong>{{signed(rating.rating)}} · League rank #{{rating.rank}}</strong><p>Predicted net points per 100 possessions above an average league player.<br />95% interval: {{signed(rating.lower)}} to {{signed(rating.upper)}}. Conditional on this checkpoint and its rules.</p></div>
    <p v-if="ratingReason">{{ratingReason}}</p>
    <p>Saved skills used in this season. Shooting skills are percentages; other skills show their stored values.</p>
    <dl><div v-for="skill in descriptors" :key="skill.key"><dt>{{skill.display_label}}</dt><dd :title="String(player.skills?.[skill.key] ?? 'Unavailable')">{{value(player,skill)}}</dd><small v-if="rating">Contribution: {{signed(rating.contributions[skill.key])}}</small></div></dl>
  </section>
</template>
<style scoped>
.season-player-card {background:#0c172b;border:1px solid #344158;border-radius:10px;padding:16px;text-align:left;white-space:normal;max-width:780px}
.season-player-card header {display:flex;align-items:baseline;flex-wrap:wrap;gap:12px}
.season-player-card header strong {font-size:17px;color:#e6edf7}
.season-player-card header span {color:#9cacc7}
.season-player-card p {font-size:12px;margin:8px 0 14px}
.season-player-card dl {display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:0}
.player-rating {margin-top:14px;padding-top:12px;border-top:1px solid #344158}
.season-player-card dl small {display:block;color:#9cacc7;margin-top:5px}
.season-player-card dt {color:#9cacc7;font-size:12px}
.season-player-card dd {margin:4px 0 0;color:#e6edf7;font-size:17px;font-variant-numeric:tabular-nums}
</style>

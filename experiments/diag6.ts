import { CFG, runEpisode, type Observation } from "./sim.js";
// Оракул: сколько кадров нужно, чтобы дойти до скорости 8, 10, 13?
const oracle=(o:Observation):"run"|"jump"|"duck"=>{
  if(o.airborne) return "run";
  if(o.high) return o.ttc<10?"duck":"run";
  return o.ttc<=4?"jump":"run";
};
for(const cap of [6000, 20000]){
  const r=runEpisode(oracle,3,cap);
  console.log(`cap=${cap}: frames=${r.frames} deathSpeed=${r.deathSpeed.toFixed(2)} buckets=${[...r.buckets.keys()].sort().join(",")}`);
}
console.log("\nКадров до скорости:");
for(const s of [7,8,10,13]) console.log(`  ${s}: ${((s-6)/CFG.ACCELERATION).toFixed(0)} кадров`);

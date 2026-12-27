import time
import numpy as np
from vision import AIR, tile_pct

BT=set("hog_rider giant royal_giant golem golemite balloon lava_hound electro_giant battle_ram ram_rider royal_hog wall_breaker goblin_giant elixir_golem_large elixir_golem_medium elixir_golem_small rune_giant skeleton_barrel".split())
ML=set("pekka mega_knight minipekka valkyrie prince dark_prince bandit lumberjack elite_barbarian knight giant_skeleton golden_knight monk boss_bandit brawler royal_ghost skeleton_king mighty_miner berserker battle_healer".split())
SW=set("skeleton goblin spear_goblin bat minion princess dart_goblin wall_breaker guard rascal_girl fire_spirit ice_spirit electro_spirit heal_spirit firecracker".split())
FB=set("musketeer wizard witch magic_archer flying_machine barbarian royal_hog mother_witch electro_wizard ice_wizard hunter zappy elixir_collector furnace goblin_hut barbarian_hut night_witch archer_queen little_prince executioner".split())
HV=set("golem pekka lava_hound mega_knight electro_giant giant giant_skeleton".split())
BLD=set("cannon tesla bomb_tower inferno_tower tombstone goblin_cage mortar x_bow".split())
SP_S=set("the_log arrows zap giant_snowball barbarian_barrel tornado earthquake".split())
SP_H=set("fireball poison lightning rocket".split())
COST={"skeletons":1,"ice_spirit":1,"fire_spirit":1,"electro_spirit":1,"heal_spirit":1,"ice_golem":2,"the_log":2,"zap":2,"giant_snowball":2,"barbarian_barrel":2,"bats":2,"goblins":2,"spear_goblins":2,"wall_breakers":2,"bomber":2,"cannon":3,"knight":3,"archers":3,"minions":3,"arrows":3,"tornado":3,"skeleton_army":3,"goblin_gang":3,"goblin_barrel":3,"princess":3,"dart_goblin":3,"guards":3,"tombstone":3,"firecracker":3,"bandit":3,"royal_ghost":3,"miner":3,"mega_minion":3,"ice_wizard":3,"earthquake":3,"fisherman":3,"hog_rider":4,"musketeer":4,"fireball":4,"valkyrie":4,"minipekka":4,"tesla":4,"baby_dragon":4,"bomb_tower":4,"mortar":4,"battle_ram":4,"dark_prince":4,"lumberjack":4,"magic_archer":4,"flying_machine":4,"hunter":4,"electro_wizard":4,"inferno_dragon":4,"night_witch":4,"poison":4,"freeze":4,"zappies":4,"skeleton_dragons":4,"mother_witch":4,"furnace":4,"goblin_cage":4,"goblin_drill":4,"mighty_miner":4,"golden_knight":4,"skeleton_king":4,"phoenix":4,"giant":5,"balloon":5,"witch":5,"wizard":5,"prince":5,"barbarians":5,"minion_horde":5,"inferno_tower":5,"bowler":5,"executioner":5,"royal_hogs":5,"ram_rider":5,"graveyard":5,"cannon_cart":5,"rascals":5,"goblin_hut":5,"archer_queen":5,"monk":5,"electro_dragon":5,"royal_giant":6,"elite_barbarians":6,"sparky":6,"giant_skeleton":6,"x_bow":6,"lightning":6,"rocket":6,"goblin_giant":6,"pekka":7,"mega_knight":7,"lava_hound":7,"royal_recruits":7,"electro_giant":7,"golem":8,"three_musketeers":9}
MEM={"lp":None,"lt":0.0,"ll":0}

def pick(st,cands,mn=0):
 el=st["elixir"]
 if el<mn:return -1,""
 for cd in cands:
  for i,nm in enumerate(st["hand"]):
   if nm==cd and el>=COST.get(nm,4) and (st["ready"][i] or el>=COST.get(nm,4)+1):return i,nm
 return -1,""

def decide(st):
 if not st["in_battle"]:return {"a":"lobby","s":-1,"x":50,"y":50,"sp":0,"r":"Lobby"}
 el,tall,en,al,now=st["elixir"],st["tall"],st["enemies"],st["allies"],time.time()
 def go(s,c,tx,ty,r):
  px,py=tile_pct(tx,ty,tall);MEM.update(lp=c,lt=now,ll=0 if tx<9 else 1)
  return {"a":"play","s":s,"x":px,"y":py,"sp":1 if (c in SP_S or c in SP_H) else 0,"r":r[:22],"card":c}
 wl=0 if st["enemy_hp"][0]<=st["enemy_hp"][1] else 1
 whp,txw=st["enemy_hp"][wl],(3.5 if wl==0 else 14.5)
 if whp<=205:
  s,c=pick(st,["fireball","poison","rocket","lightning"])
  if s>=0:return go(s,c,txw,25.0,f"Finish {c}")
 if whp<=105:
  s,c=pick(st,["the_log","arrows","zap","giant_snowball"])
  if s>=0:return go(s,c,txw,24.0 if c=="the_log" else 25.0,f"Finish {c}")
 th=sorted([e for e in en if e["y"]<=17.5],key=lambda u:u["y"])
 has_b=any(a["u"] in BLD and a["y"]<=14.5 for a in al)
 air=[e for e in th if e["u"] in AIR]
 if air:
  t=air[0];rt=t["x"]>=9
  if t["u"]=="balloon" and t["y"]<=11.5:
   s,c=pick(st,["fireball","ice_spirit","tesla","musketeer","arrows"])
   if s>=0:
    if c=="fireball":return go(s,c,t["x"],max(6.0,t["y"]-1.5),"FB Balloon")
    if c=="tesla":return go(s,c,8.5 if rt else 9.5,10.5,"Tesla Balloon")
    if c=="musketeer":return go(s,c,7.0 if rt else 11.0,8.0,"Musk Balloon")
    return go(s,c,t["x"],max(6.0,t["y"]-2.0),f"{c} Balloon")
  s,c=pick(st,["musketeer","tesla","baby_dragon","archers","wizard","ice_spirit","arrows","firecracker","mega_minion","minions","electro_wizard","hunter","fireball"])
  if s>=0:
   if c in SP_S or c in SP_H:return go(s,c,t["x"],max(5.5,t["y"]-1.0),f"{c} air")
   return go(s,c,(8.5 if rt else 9.5) if c in BLD else (7.5 if rt else 10.5),10.5 if c in BLD else 8.5,f"{c} vs {t['u']}")
 bt=[e for e in th if e["u"] in BT]
 if bt:
  t=bt[0];rt=t["x"]>=9
  if not has_b:
   s,c=pick(st,["cannon","tesla","bomb_tower","inferno_tower","tombstone","goblin_cage"])
   if s>=0:return go(s,c,8.0 if rt else 9.5,10.5 if t["y"]>=11.5 else 9.0,f"{c} kite {t['u']}")
  s,c=pick(st,["skeletons","ice_spirit","minipekka","musketeer","valkyrie","knight","ice_golem","fireball","the_log"])
  if s>=0:return go(s,c,(7.5 if rt else 10.5) if c=="musketeer" else t["x"],8.0 if c=="musketeer" else max(5.5,t["y"]-1.5),f"{c} vs {t['u']}")
 sw=[e for e in th if e["u"] in SW]
 if len(sw)>=2 or any(e["u"] in ("princess","dart_goblin","wall_breaker","goblin") and e["y"]<=15.5 for e in sw):
  t=sw[0];s,c=pick(st,["the_log","arrows","zap","giant_snowball","valkyrie","ice_spirit","ice_golem","bomber","baby_dragon"])
  if s>=0:return go(s,c,t["x"],max(5.5,t["y"]-1.5),f"{c} swarm")
 ml=[e for e in th if e["u"] in ML]
 if ml:
  t=ml[0];rt=t["x"]>=9
  if t["y"]>=9.0:
   s,c=pick(st,["ice_golem"])
   if s>=0:return go(s,c,7.5 if rt else 10.5,12.5,f"IG kite {t['u']}")
  if not has_b and el>=4:
   s,c=pick(st,["cannon","tesla","bomb_tower","inferno_tower","tombstone"])
   if s>=0:return go(s,c,8.0 if rt else 9.5,10.0,f"{c} pull {t['u']}")
  s,c=pick(st,["skeletons","ice_spirit","musketeer","valkyrie","knight","minipekka","ice_golem"])
  if s>=0:return go(s,c,(7.5 if rt else 10.5) if c=="musketeer" else (8.5 if rt else 9.5),7.5 if c=="musketeer" else max(6.5,min(11.5,t["y"]-1.5)),f"{c} vs {t['u']}")
 fb=[e for e in en if e["u"] in FB and e["y"]<=26.5]
 if len(fb)>=2:
  for a in fb:
   cl=[b for b in fb if (a["x"]-b["x"])**2+(a["y"]-b["y"])**2<=7.8]
   if len(cl)>=2:
    s,c=pick(st,["fireball","poison"])
    if s>=0:return go(s,c,float(np.mean([u["x"] for u in cl])),max(6.0,float(np.mean([u["y"] for u in cl]))-0.5),f"{c} x{len(cl)}")
 if th and el>=3:
  t=th[0];rt=t["x"]>=9
  s,c=pick(st,["skeletons","ice_spirit","ice_golem","cannon","musketeer","valkyrie","knight","minipekka","the_log"])
  if s>=0:return go(s,c,(8.0 if rt else 9.5) if c in BLD else t["x"],10.0 if c in BLD else max(6.0,t["y"]-1.5),f"Def {c}")
 if MEM["lp"]=="ice_golem" and (now-MEM["lt"])<=2.6 and el>=4:
  s,c=pick(st,["hog_rider","ram_rider","battle_ram"])
  if s>=0:return go(s,c,2.0 if MEM["ll"]==0 else 15.5,14.0,"Hog+IG push!")
 hv=[e for e in en if e["u"] in HV and e["y"]>=21.0]
 if hv and el>=4:
  s,c=pick(st,["hog_rider","ram_rider","battle_ram","royal_hogs"])
  if s>=0:return go(s,c,15.5 if hv[0]["x"]<9 else 2.0,14.0,f"Punish {hv[0]['u']}")
 ap=[a for a in al if a["u"] in ("giant","golem","ice_golem","valkyrie","knight","pekka") and 11.0<=a["y"]<=20.0]
 if ap and el>=4:
  s,c=pick(st,["hog_rider","musketeer","baby_dragon","ice_spirit","skeletons"])
  if s>=0:return go(s,c,ap[0]["x"],min(14.0,max(9.0,ap[0]["y"]-2.0)),f"Sup {c}")
 rt_w=(wl==1);bx=15.5 if rt_w else 2.0
 if el>=6 and "ice_golem" in st["hand"] and "hog_rider" in st["hand"]:
  s,c=pick(st,["ice_golem"])
  if s>=0:return go(s,c,14.5 if rt_w else 3.0,14.0,"IG+Hog combo")
 if el>=7:
  s,c=pick(st,["hog_rider","ram_rider","battle_ram","royal_hogs","goblin_barrel"])
  if s>=0:return go(s,c,(14.5 if rt_w else 3.5) if c=="goblin_barrel" else bx,25.0 if c=="goblin_barrel" else 14.0,f"Hog {'R' if rt_w else 'L'} push")
 if el>=9:
  s,c=pick(st,["skeletons","ice_spirit","ice_golem","giant","musketeer","baby_dragon","valkyrie","knight","the_log"])
  if s>=0:
   if c=="the_log":return go(s,c,14.5 if rt_w else 3.5,14.0,"Cycle Log")
   if c in ("skeletons","ice_spirit"):return go(s,c,8.5,1.8,f"Cycle {c}")
   return go(s,c,14.5 if rt_w else 3.5,2.5,f"Back {c}")
 return {"a":"wait","s":-1,"x":50,"y":50,"sp":0,"r":f"Wait E{el}"}
# END

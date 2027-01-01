"""Harness local (localhost) para teste E2E com Playwright do núcleo da galeria.

A interface de produção é Desktop/Tkinter, que não pode ser dirigida por um
navegador. Este harness expõe os mesmos controles e atalhos numa página HTML
servida localmente (sem rede externa) e executa as ações diretamente sobre o
``GalleryJob`` real (manifesto, recortes 112x112 e validações). Assim o teste
Playwright cobre o fluxo completo ponta a ponta com o mesmo contrato de dados.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.gallery_builder import DetectedFace, GalleryJob, normalize_identity

PAGE = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>Face Gallery E2E Harness</title>
<style>
body{background:#101418;color:#e8edf3;font-family:'Segoe UI',sans-serif;margin:16px}
button,input{background:#28313a;color:#e8edf3;border:1px solid #36414c;padding:6px 10px;margin:4px}
button.accent{background:#2070b0;border:0;font-weight:bold}
.selected{outline:3px solid #f0b23c}
.face{display:inline-block;padding:8px;margin:4px;border:1px solid #36414c;cursor:pointer}
.group,.child{padding:4px 8px}
.parent-name{cursor:pointer;font-weight:bold}
</style></head><body>
<h1>Face Gallery Manager (harness E2E)</h1>
<div id="status">Processando</div>
<div id="progress">0%</div>
<div>
  <label>Imagem: <span id="source"></span></label>
  <div id="canvas"></div>
</div>
<div>
  <input id="new-identity" placeholder="Nome Sobrenome [Sobrenome ...]">
  <button id="create-identity">Criar identidade</button>
  <select id="identity-list" size="4"></select>
</div>
<div>
  <button id="ignore-btn">Ignorar (Espaço)</button>
  <button id="assign-btn" class="accent">Confirmar identidade (Enter)</button>
</div>
<h2>Atribuídos</h2>
<input id="agg-search" placeholder="Buscar atribuídos...">
<button id="select-all-btn">Selecionar todos</button>
<div id="agg-tree"></div>
<button id="edit-selected-btn" class="accent">Editar selecionados</button>
<button id="desagregar-btn">Desagregar</button>
<div id="edit-banner" hidden>EDITANDO</div>
<script>
let state=null, selected=new Set(), aggSelected=new Set(), editMode=false, visibleAssignments=[];
let collapsed=new Set(), identity='';

async function api(type, payload={}){
  const r=await fetch('/api/action',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({type,...payload})});
  const data=await r.json();
  if(!r.ok){ alert(data.error||'erro'); return null; }
  return data;
}
async function refresh(){
  state=await (await fetch('/api/state')).json();
  if(state.current){
    const valid=new Set(state.current.faces.map(f=>f.face_index));
    for(const i of [...selected]) if(!valid.has(i)) selected.delete(i);
    if(selected.size===0){
      const first=state.current.faces.find(f=>!state.current.assigned.includes(f.face_index)
        && !state.current.ignored.includes(f.face_index));
      if(first) selected.add(first.face_index);
    }
  }
  const validAgg=new Set(state.assignments.map(a=>a.index));
  for(const i of [...aggSelected]) if(!validAgg.has(i)) aggSelected.delete(i);
  render();
}
function render(){
  editMode=state.edit_mode;
  document.getElementById('status').textContent=state.pending_review===0?'Concluído':'Processando';
  document.getElementById('progress').textContent=state.pending_review+' pendente(s)';
  document.getElementById('source').textContent=state.current?state.current.source:'';
  const canvas=document.getElementById('canvas'); canvas.innerHTML='';
  if(state.current){
    const faces=[...state.current.faces].sort((a,b)=>b.det_score-a.det_score);
    faces.forEach((f,rank)=>{
      const d=document.createElement('div'); d.className='face'+(selected.has(f.face_index)?' selected':'');
      d.dataset.rank=String(rank+1); d.dataset.index=String(f.face_index);
      d.textContent=`#${rank+1} (${f.det_score.toFixed(2)})`;
      d.onclick=()=>{toggleFace(f.face_index)};
      canvas.appendChild(d);
    });
  }
  const list=document.getElementById('identity-list'); list.innerHTML='';
  for(const name of state.identities){
    const o=document.createElement('option'); o.value=name; o.textContent=name; list.appendChild(o);
  }
  if(identity && state.identities.includes(identity)) list.value=identity;
  if(!identity) identity=list.value||state.identities[0]||'';

  const q=document.getElementById('agg-search').value.trim().toLowerCase();
  const groups={};
  for(const a of state.assignments){
    const text=(a.identity+' '+a.source_path+' '+(a.saved_path||'')).toLowerCase().replace(/[_-]/g,' ');
    if(q && !q.split(/\\s+/).every(t=>text.includes(t))) continue;
    (groups[a.identity]||=[]).push(a);
  }
  visibleAssignments=Object.values(groups).flat();
  const tree=document.getElementById('agg-tree'); tree.innerHTML='';
  for(const ident of Object.keys(groups).sort()){
    const items=groups[ident], row=document.createElement('div'); row.className='group'; row.dataset.identity=ident;
    const tog=document.createElement('button'); tog.className='toggle';
    tog.textContent=collapsed.has(ident)?'▸':'▾';
    tog.onclick=()=>{collapsed.has(ident)?collapsed.delete(ident):collapsed.add(ident);render()};
    const cb=document.createElement('input'); cb.type='checkbox'; cb.className='parent-cb';
    cb.checked=items.every(i=>aggSelected.has(i.index)); cb.indeterminate=!cb.checked&&items.some(i=>aggSelected.has(i.index));
    cb.onchange=()=>setGroup(ident,cb.checked);
    const name=document.createElement('span'); name.className='parent-name'; name.textContent=ident+' ('+items.length+')';
    name.onclick=()=>setGroup(ident,!items.every(i=>aggSelected.has(i.index)));
    row.append(tog,cb,name); tree.appendChild(row);
    if(collapsed.has(ident)) continue;
    for(const item of items){
      const c=document.createElement('div'); c.className='child'; c.dataset.index=String(item.index);
      const ccb=document.createElement('input'); ccb.type='checkbox'; ccb.checked=aggSelected.has(item.index);
      ccb.onchange=()=>{ccb.checked?aggSelected.add(item.index):aggSelected.delete(item.index);render()};
      c.append(ccb,document.createTextNode(item.source_path.split('/').pop())); tree.appendChild(c);
    }
  }
  document.getElementById('edit-banner').hidden=!editMode;
  document.getElementById('select-all-btn').textContent=
    visibleAssignments.length && visibleAssignments.every(i=>aggSelected.has(i.index))
      ?'Limpar seleção':'Selecionar todos';
}
function setGroup(ident,value){
  const items=state.assignments.filter(a=>a.identity===ident);
  for(const a of items) value?aggSelected.add(a.index):aggSelected.delete(a.index);
  render();
}
function toggleFace(i){selected.has(i)?selected.delete(i):selected.add(i);render()}
async function selectRank(rank,additive){
  const faces=[...state.current.faces].sort((a,b)=>b.det_score-a.det_score);
  const f=faces[rank-1]; if(!f) return;
  if(additive){selected.has(f.face_index)?selected.delete(f.face_index):selected.add(f.face_index)}
  else selected=new Set([f.face_index]);
  render();
}
async function assign(){
  if(!state.current||selected.size===0) return;
  const payload={source:state.current.source,face_indices:[...selected].sort((a,b)=>a-b),
    identity:identity||document.getElementById('new-identity').value};
  const res=await api(editMode?'reassign':'assign',editMode?{indices:[...aggSelected],identity:identity}:payload);
  if(res){selected.clear();await refresh()}
}
async function ignore(){
  if(!state.current||editMode) return;
  let indices=[...selected].filter(i=>i>=0);
  if(!indices.length){const f=state.current.faces.find(f=>!state.current.assigned.includes(f.face_index)
    && !state.current.ignored.includes(f.face_index)); if(f) indices=[f.face_index]}
  if(indices.length){await api('ignore',{source:state.current.source,face_indices:indices});
    selected.delete(indices[0]);await refresh()}
}
document.getElementById('create-identity').onclick=async()=>{
  const raw=document.getElementById('new-identity').value;
  const res=await api('create_identity',{identity:raw});
  if(res){identity=res.identity;document.getElementById('new-identity').value='';
    document.getElementById('new-identity').blur();await refresh()}
};
document.getElementById('ignore-btn').onclick=ignore;
document.getElementById('assign-btn').onclick=assign;
document.getElementById('select-all-btn').onclick=()=>{
  const all=visibleAssignments;
  const on=all.length>0&&all.every(a=>aggSelected.has(a.index));
  for(const a of all) on?aggSelected.delete(a.index):aggSelected.add(a.index);
  render();
};
document.getElementById('edit-selected-btn').onclick=async()=>{
  const res=await api('begin_edit',{indices:[...aggSelected]}); if(res) await refresh();
};
document.getElementById('desagregar-btn').onclick=async()=>{
  const res=await api('unassign',{indices:[...aggSelected]}); if(res){aggSelected.clear();await refresh()}
};
document.getElementById('agg-search').oninput=render;
document.addEventListener('keydown',async e=>{
  if(e.key==='Escape'){document.activeElement.blur();return}
  if(/^[1-9]$/.test(e.key)&&document.activeElement.tagName!=='INPUT'){await selectRank(Number(e.key),e.shiftKey);return}
  if(e.code==='Space'&&document.activeElement.tagName!=='INPUT'){e.preventDefault();await ignore();return}
  if(e.key==='Enter'){
    if(document.activeElement.id==='new-identity'){document.getElementById('create-identity').click();return}
    await assign();
  }
});
refresh();
</script></body></html>"""


class GalleryE2EServer:
    """Servidor localhost que liga a página de teste ao ``GalleryJob`` real."""

    def __init__(self, job: GalleryJob, faces_by_source: dict[str, list[DetectedFace]]) -> None:
        self.job = job
        self.faces_by_source = faces_by_source
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> None:
        job, faces = self.job, self.faces_by_source

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def _json(self, status: int, payload: Any) -> None:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/state":
                    self._json(200, self._state(job, faces))
                    return
                data = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    result = self._action(job, faces, body)
                    self._json(200, result)
                except ValueError as error:
                    self._json(400, {"error": str(error)})

            @staticmethod
            def _state(j: GalleryJob, fmap: dict[str, list[DetectedFace]]) -> dict[str, Any]:
                images = j.list_input_images()
                status = j._manifest.get("status", {})
                current = None
                for path in images:
                    key = j._relative_key(path)
                    entry = status.get(key, {})
                    n_faces = int(entry.get("n_faces", 0))
                    if n_faces > 0 and j._resolved_face_count(entry, key) < n_faces:
                        entry["assigned_faces"] = sorted(j._assigned_face_indices(key))
                        current = {"source": key, "faces": [
                            {"face_index": face.face_index, "det_score": round(float(face.det_score), 4),
                             "bbox": [round(float(v), 2) for v in face.bbox]}
                            for face in fmap.get(key, [])
                        ], "assigned": entry["assigned_faces"],
                            "ignored": [int(i) for i in entry.get("ignored_faces", [])]}
                        break
                return {
                    "current": current,
                    "identities": j.identities(),
                    "assignments": j.list_assignments(include_unassigned=False),
                    "stats": j.stats(),
                    "pending_review": j.pending_review_count(),
                    "edit_mode": False,
                }

            @staticmethod
            def _action(
                j: GalleryJob,
                fmap: dict[str, list[DetectedFace]],
                body: dict[str, Any],
            ) -> dict[str, Any]:
                kind = body.get("type")
                if kind == "create_identity":
                    return {"identity": normalize_identity(str(body.get("identity", "")))}
                if kind == "assign":
                    source = str(body.get("source", ""))
                    faces = [fmap[source][int(i)] for i in body.get("face_indices", [])]
                    return {"saved": [str(p) for p in j.assign_identity(str(body["identity"]), faces)]}
                if kind == "ignore":
                    source = str(body.get("source", ""))
                    faces = [fmap[source][int(i)] for i in body.get("face_indices", [])]
                    j.ignore_faces(faces)
                    return {"ignored": len(faces)}
                if kind == "reassign":
                    indices = [int(i) for i in body.get("indices", [])]
                    assignments = j.list_assignments(include_unassigned=False)
                    by_idx = {int(a["index"]): a for a in assignments}
                    faces = [fmap[str(by_idx[i]["source_path"])][int(by_idx[i]["face_index"])]
                             for i in indices if i in by_idx]
                    return {"saved": [str(p) for p in j.reassign(indices, str(body["identity"]), faces)]}
                if kind == "unassign":
                    for i in body.get("indices", []):
                        j.unassign(int(i), delete_crop=False)
                    return {"unassigned": len(body.get("indices", []))}
                if kind == "begin_edit":
                    return {"indices": [int(i) for i in body.get("indices", [])]}
                raise ValueError(f"Ação desconhecida: {kind}")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


def run_with_harness(
    job: GalleryJob,
    faces_by_source: dict[str, list[DetectedFace]],
    fn: Callable[[str], None],
) -> None:
    """Inicia o servidor local, executa ``fn(url)`` e encerra o servidor."""
    server = GalleryE2EServer(job, faces_by_source)
    server.start()
    try:
        fn(server.url)
    finally:
        server.stop()

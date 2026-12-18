import {useState} from 'react'
import {ArrowUpRight,Timer} from 'lucide-react'
import {ResponsiveContainer,BarChart,Bar,PieChart,Pie,Cell,XAxis,YAxis,Tooltip,CartesianGrid} from 'recharts'
import {classes,colors,labels,type Statistics,type Row,type Model} from '../types'
import {asset,percent,stamp} from '../services/api'
import {Heading,Badge,Start,Export,useData} from '../components/shared'

export function Dashboard(){
  const {data:s,pending}=useData<Statistics>('/stats')
  if(!s)return pending
  const distribution=classes.map(k=>({name:labels[k],value:s.counts[k],color:colors[k]}))
  return <>
    <Heading tag="Activité de l’atelier" title="Tableau de bord"><Start title="Nouvelle inspection"/></Heading>
    {!s.total?<div className="card empty">Aucune inspection enregistrée. Les statistiques apparaîtront après la première analyse.</div>:<>
      <div className="grid kpis">
        <div className="card"><span>Inspections réalisées</span><strong>{s.total}</strong></div>
        {classes.map(k=><div className="card" key={k}><Badge value={k}/><strong>{s.counts[k]}</strong></div>)}
      </div>
      <div className="grid charts">
        <section className="card">
          <h2>Distribution des classes</h2>
          <ResponsiveContainer width="100%" height={214}>
            <PieChart><Pie data={distribution} dataKey="value" innerRadius={60} outerRadius={93} paddingAngle={2} isAnimationActive={false}>
              {distribution.map(c=><Cell key={c.name} fill={c.color}/>)}
            </Pie><Tooltip/></PieChart>
          </ResponsiveContainer>
          {classes.map(k=><div className="paired" key={k}><span>{labels[k]}</span><b>{percent(s.counts[k]/s.total)}</b></div>)}
        </section>
        <section className="card">
          <h2>Inspections par jour actif</h2>
          <ResponsiveContainer width="100%" height={259}>
            <BarChart data={s.timeline}>
              <CartesianGrid vertical={false} stroke="#edf1f6"/>
              <XAxis dataKey="day" fontSize={12} tickFormatter={d=>d.split('-').reverse().join('/')} axisLine={false} tickLine={false}/>
              <YAxis allowDecimals={false} width={30} axisLine={false} tickLine={false}/>
              <Bar dataKey="count" name="Inspections" maxBarSize={46} fill="#3464da" radius={[6,6,0,0]} isAnimationActive={false}/><Tooltip/>
            </BarChart>
          </ResponsiveContainer>
          <div className="paired"><span><Timer size={16}/> Temps de traitement moyen</span><b>{s.average_ms?.toFixed(1)} ms</b></div>
        </section>
      </div>
      <p>Les compteurs portent sur les prédictions enregistrées, y compris les inspections répétées d’une même pièce.</p>
    </>}
  </>
}

export function Log(){
  const [query,filter]=useState({q:'',label:'',start:'',end:''})
  const [offset,go]=useState(0)
  const search=new URLSearchParams(Object.entries(query).filter(([,v])=>v)).toString()
  const {data,pending}=useData<{total:number,items:Row[]}>('/history?limit=10&offset='+offset+'&'+search)
  function field(name:keyof typeof query){
    return {value:query[name],onChange:(e:React.ChangeEvent<HTMLInputElement|HTMLSelectElement>)=>{
      filter({...query,[name]:e.target.value});go(0)
    }}
  }
  return <>
    <Heading title="Historique des inspections" tag="Traçabilité"><Export query={search}/></Heading>
    <section className="card">
      <div className="filters">
        <label>Rechercher<input type="search" maxLength={150} placeholder="Nom de fichier" {...field('q')}/></label>
        <label>Classe<select {...field('label')}><option value="">Toutes les classes</option>
          {classes.map(k=><option key={k} value={k}>{labels[k]}</option>)}</select></label>
        <label>Du<input type="date" {...field('start')}/></label>
        <label>Au<input type="date" {...field('end')}/></label>
      </div>
      {!data?pending:!data.total?<div className="empty">{search?'Aucune inspection pour ces critères.':'Aucune inspection enregistrée.'}</div>:<>
        <div className="table"><table>
          <thead><tr>{['Image','Date et heure','Classe','Confiance','Durée','Avis','Détail'].map(t=><th key={t}>{t}</th>)}</tr></thead>
          <tbody>{data.items.map(r=><tr key={r.id}>
            <td><a href={'#resultats/'+r.id}>{r.filename}</a></td><td>{stamp(r.created_at)}</td>
            <td><Badge value={r.predicted_class}/></td><td>{percent(r.confidence)}</td>
            <td>{r.total_processing_time_ms.toFixed(1)} ms</td>
            <td>{r.feedback_status?(r.feedback_status==='correct'?'Validée':'Corrigée'):'—'}</td>
            <td><a aria-label={'Détail '+r.id} href={'#resultats/'+r.id}><ArrowUpRight size={18}/></a></td>
          </tr>)}</tbody>
        </table></div>
        <div className="paired pagination"><span>{offset+1} – {offset+data.items.length} sur {data.total}</span>
          <div className="actions"><button disabled={!offset} onClick={()=>go(offset-10)}>Précédent</button>
          <button disabled={offset+10>=data.total} onClick={()=>go(offset+10)}>Suivant</button></div>
        </div>
      </>}
    </section>
  </>
}

export function ModelPage(){
  const {data:m,pending}=useData<Model>('/model-info')
  if(!m)return pending
  const d=m.dataset_summary
  const cm=m.models.resnet18_improved.test_metrics.confusion_matrix
  return <>
    <Heading title="Modèles et évaluation" tag={m.framework+' · '+m.architecture}/>
    <p className="notice">{m.ai_notice}</p>
    <div className="grid columns model">
      <section className="card"><h2>Magnetic Tile Surface Defects</h2>
        <p>{d.total_images_used} images · {d.split_sizes.train} en entraînement, {d.split_sizes.val} en validation et {d.split_sizes.test} en test.</p>
        {m.classes.map(c=><div className="paired" key={c.name}><Badge value={c.name}/><span>{c.source_folders.join(', ')} · {d.target_class_counts[c.name]}</span></div>)}
        <p>{m.mapping_note}</p>
      </section>
      <section className="card"><h2>Comparaison sur le test</h2>
        <div className="table"><table>
          <thead><tr><th>Architecture</th><th>Accuracy</th><th>Macro-F1</th><th>Rappel critique</th></tr></thead>
          <tbody>{Object.entries(m.models).map(([key,{test_metrics:t}])=>
            <tr key={key}><td>{key==='baseline_cnn'?'BaselineCNN':'ResNet-18'}</td><td>{percent(t.accuracy)}</td>
              <td>{t.macro_f1.toFixed(4)}</td><td>{percent(t.critical_recall)}</td></tr>)}</tbody>
        </table></div>
        {Object.values(m.models).map(v=><p key={v.architecture_label}>{v.architecture_label}</p>)}
        <small>Entrées RGB 224 × 224 · Normalisation ImageNet</small>
      </section>
    </div>
    <section className="card block"><h2>Matrices de confusion</h2>
      <p>BaselineCNN prédit la classe majoritaire pour toutes les images. ResNet-18 classe {cm[2][0]} pièces critiques sur {cm[2].reduce((a,b)=>a+b)} comme normales.</p>
      <img src={asset('confusion_matrix.png')} alt="Matrices de confusion des deux réseaux"/>
      <h2>Courbes d’apprentissage</h2><img src={asset('training_curves.png')} alt="Pertes et scores par époque"/>
      <h2>Limites d’utilisation</h2>{m.limitations.map(line=><p key={line}>{line}</p>)}
    </section>
  </>
}

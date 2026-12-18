import {useState,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {Scan,House,ScanLine,ChartNoAxesCombined,History,BrainCircuit,ClipboardCheck} from 'lucide-react'
import {api} from './services/api'
import {Home} from './pages/Home'
import {Inspect,Results} from './pages/Inspection'
import {Dashboard,Log,ModelPage} from './pages/Monitoring'
import './style.css'

const menu=[
  ['accueil','Accueil',House],['inspection','Inspection',ScanLine],['resultats','Résultats',ClipboardCheck],
  ['tableau','Tableau de bord',ChartNoAxesCombined],['historique','Historique',History],['modele','Modèle',BrainCircuit],
] as const

function App(){
  const [route,setRoute]=useState(location.hash)
  const [online,status]=useState<boolean>()
  const [page,id]=route.slice(1).split('/')
  const active=page||'accueil'
  useEffect(()=>{
    function change(){setRoute(location.hash);window.scrollTo(0,0)}
    window.addEventListener('hashchange',change)
    return ()=>window.removeEventListener('hashchange',change)
  },[])
  useEffect(()=>{
    function health(){
      api<{model_loaded:boolean}>('/health').then(data=>status(data.model_loaded)).catch(()=>status(false))
    }
    health()
    const timer=setInterval(health,30000)
    return ()=>clearInterval(timer)
  },[])
  useEffect(()=>{
    const current=document.querySelector('nav .active')
    current?.scrollIntoView({block:'nearest',inline:'nearest'})
    document.title=(current?.textContent||'Accueil')+' · TileVision AI'
  },[active])
  return <>
    <header><div className="shell">
      <a href="#accueil" className="brand"><Scan strokeWidth={2.6}/><strong>TileVision <em>AI</em></strong></a>
      <nav>{menu.map(([key,text,Icon])=><a key={key} href={'#'+key} className={active===key?'active':''} aria-current={active===key?'page':undefined}><Icon size={17}/>{text}</a>)}</nav>
      <span className={'health '+(online?'on':'')}><i/>{online===undefined?'Connexion…':online?'IA en ligne':'IA hors ligne'}</span>
    </div></header>
    <main className="shell" key={route}>
      {active==='inspection'?<Inspect sampleId={id}/>:active==='resultats'?<Results id={id||sessionStorage.getItem('last')}/>:
       active==='tableau'?<Dashboard/>:active==='historique'?<Log/>:active==='modele'?<ModelPage/>:<Home/>}
    </main>
    <footer className="shell">TileVision AI · Master SDIA <span>Aide à l’inspection par IA · Validation humaine nécessaire</span></footer>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)

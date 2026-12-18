import {useState, useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {api} from './services/api'
import {Home} from './pages/Home'
import {Inspect,Results} from './pages/Inspection'
import {Dashboard,Log,ModelPage} from './pages/Monitoring'
import './styles/theme.css'
import './style.css'

const menu = {
  accueil: 'Accueil', inspection: 'Inspection', resultats: 'Résultats',
  tableau: 'Tableau de bord', historique: 'Historique', modele: 'Modèle',
}

function App() {
  const [route,setRoute] = useState(location.hash)
  const [online,status] = useState<boolean>()
  const [page,id] = route.slice(1).split('/')
  const active = Object.hasOwn(menu,page) ? page as keyof typeof menu : 'accueil'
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
  useEffect(()=>{document.title=menu[active]+' · TileVision AI'},[active])
  return <>
    <header><div className="shell topbar">
      <a href="#accueil" className="brand" aria-label="TileVision AI">
        <span className="mark" aria-hidden="true"/>TileVision AI
      </a>
      <nav aria-label="Navigation principale">
        {Object.entries(menu).map(([key,text])=>
          <a key={key} href={'#'+key} aria-current={active===key?'page':undefined}>{text}</a>)}
      </nav>
      <span role="status" className={'health '+(online?'on':'')}>
        <i/>{online===undefined?'Connexion…':online?'En ligne':'Hors ligne'}
      </span>
    </div></header>
    <main className="shell" key={route}>
      {active==='inspection'?<Inspect sampleId={id}/>:active==='resultats'?<Results id={id||sessionStorage.getItem('last')}/>:
       active==='tableau'?<Dashboard/>:active==='historique'?<Log/>:active==='modele'?<ModelPage/>:<Home/>}
    </main>
    <footer className="shell"><span>TileVision AI · ENSET Mohammedia</span><span>Aide à l’inspection par IA · Validation humaine nécessaire</span></footer>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)

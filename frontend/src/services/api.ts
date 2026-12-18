export const base = (import.meta.env.VITE_API_URL || '/api').replace(/\/$/, '')
export const asset = (name:string) => base + '/assets/' + name
export const sample = (n:number) => asset('exemple_' + n + '.jpg')
export const percent = (n:number) => (n*100).toLocaleString('fr-FR',{maximumFractionDigits:2})+' %'
export const stamp = (s:string) => new Date(s.replace(' ','T')).toLocaleString('fr-FR',{dateStyle:'short',timeStyle:'short'})
export function validate(file: Pick<File,'name'|'size'|'type'>) {
  if (!/\.(jpg|jpeg|png|webp|bmp|tiff?)$/i.test(file.name) ||
      (file.type && !/^image\/(jpeg|jpg|png|webp|bmp|tiff)$/i.test(file.type)))
    return 'Format non accepté. Utilisez une image JPG, PNG, BMP, WebP ou TIFF.'
  if (!file.size) return 'Ce fichier est vide.'
  if (file.size>10*1024*1024) return 'Le fichier dépasse la limite de 10 Mo.'
  return ''
}
export async function request(path:string,init:RequestInit={}){
  let response:Response
  try {
    response=await fetch(base+path,{signal:AbortSignal.timeout(45000),...init})
  } catch (error) {
    if (error instanceof Error && error.name==='TimeoutError') throw new Error('Délai dépassé. Consultez l’historique avant de réessayer.')
    throw new Error('Connexion au service impossible. Vérifiez la disponibilité de l’API.')
  }
  if (!response.ok) {
    const data=await response.json().catch(()=>null)
    throw new Error(data?.detail ? 'HTTP '+response.status+' · '+data.detail : 'Service indisponible (HTTP '+response.status+').')
  }
  return response
}
export async function api<T>(path:string,init?:RequestInit):Promise<T>{
  return (await request(path,init)).json()
}

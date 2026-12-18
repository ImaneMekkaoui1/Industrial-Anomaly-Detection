import {afterEach,describe,expect,it,vi} from 'vitest'
import {api,percent,validate} from './api'

describe('operator input',()=>{
  const file={name:'tile.JPG',type:'image/jpeg',size:10*1024*1024}
  it('accepts uppercase extensions at the size limit',()=>expect(validate(file)).toBe(''))
  it('rejects excess bytes',()=>expect(validate({...file,size:file.size+1})).toContain('10 Mo'))
  it('rejects an empty image',()=>expect(validate({...file,size:0})).toContain('vide'))
  it('rejects non-image extensions',()=>expect(validate({...file,name:'tile.txt'})).toContain('Format'))
  it('rejects an incompatible MIME type',()=>expect(validate({...file,type:'text/plain'})).toContain('Format'))
  it('formats percentages for French readers',()=>expect(percent(.9752)).toBe('97,52 %'))
})

describe('network errors',()=>{
  afterEach(()=>vi.unstubAllGlobals())
  it('reports a failed connection',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(api('/health')).rejects.toThrow('Connexion')
  })
  it('passes server validation errors through',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockResolvedValue(Response.json({detail:'Image corrompue'},{status:400})))
    await expect(api('/predict')).rejects.toThrow('Image corrompue')
  })
  it('handles non-JSON proxy errors',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockResolvedValue(new Response('Gateway error',{status:502})))
    await expect(api('/stats')).rejects.toThrow('502')
  })
})

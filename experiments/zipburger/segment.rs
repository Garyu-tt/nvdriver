use crate::dictionary::{BlockRef,encode_indexed,adaptive_size,pack_refs,index_width,unpack_ref};
pub const HEADER:usize=9;
/// Format: tag u8, block count u32 LE, basis count u32 LE, payload.
/// Caller provides bounded scratch and output of at least raw size + HEADER.
pub fn encode_segment(w:&[u8], bases:&mut [[u8;16]], refs:&mut [BlockRef], slots:&mut [u32], out:&mut [u8])->Option<usize>{
    if w.is_empty() || w.len()%17!=0 || w.chunks_exact(17).any(|b|b[0]==255){return None;}
    let n=w.len()/17;
    if n>u32::MAX as usize || out.len()<w.len().checked_add(HEADER)?{return None;}
    let k=encode_indexed(w,bases,refs,slots).filter(|&k|adaptive_size(k,n).is_some_and(|s|s<w.len()));
    out[1..5].copy_from_slice(&(n as u32).to_le_bytes());
    if let Some(k)=k{
        let size=adaptive_size(k,n)?;
        out[0]=1;out[5..9].copy_from_slice(&(k as u32).to_le_bytes());
        for (b,d) in bases[..k].iter().zip(out[9..9+k*16].chunks_exact_mut(16)){d.copy_from_slice(b);}
        pack_refs(refs,k,&mut out[9+k*16..9+size])?;
        Some(9+size)
    }else{
        out[0]=0;out[5..9].fill(0);out[9..9+w.len()].copy_from_slice(w);Some(9+w.len())
    }
}
pub fn decode_segment(src:&[u8],out:&mut [u8])->Option<()>{
    if src.len()<9{return None;}
    let n=u32::from_le_bytes(src[1..5].try_into().ok()?) as usize;
    let k=u32::from_le_bytes(src[5..9].try_into().ok()?) as usize;
    if n==0 || out.len()!=n.checked_mul(17)?{return None;}
    match src[0]{
        0=>{if k!=0 || src.len()!=9usize.checked_add(out.len())? || src[9..].chunks_exact(17).any(|b|b[0]==255){return None;}out.copy_from_slice(&src[9..]);}
        1=>{if k>n || src.len()!=9usize.checked_add(adaptive_size(k,n)?)?{return None;}
            let end=9+k*16;let stride=index_width(k)?+1;
            for r in src[end..].chunks_exact(stride){unpack_ref(r,k)?;}
            for (r,b) in src[end..].chunks_exact(stride).zip(out.chunks_exact_mut(17)){
                let r=unpack_ref(r,k)?;let p=9+r.basis as usize*16;b[0]=r.scale;b[1..].copy_from_slice(&src[p..p+16]);
            }
        }
        _=>return None
    }
    Some(())
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test] fn roundtrip(){
 let mut w=[0u8;68];for b in w.chunks_exact_mut(17){b[0]=127;}
 let mut bases=[[0;16];4];let mut refs=core::array::from_fn::<_,4,_>(|_|BlockRef{basis:0,scale:0});let mut slots=[0;8];let mut buf=[0;77];let mut out=[0;68];
 let n=encode_segment(&w,&mut bases,&mut refs,&mut slots,&mut buf).unwrap();assert_eq!(n,33);decode_segment(&buf[..n],&mut out).unwrap();assert_eq!(w,out);
 for (i,b) in w.chunks_exact_mut(17).enumerate(){b[1]=i as u8;}
 let n=encode_segment(&w,&mut bases,&mut refs,&mut slots,&mut buf).unwrap();assert_eq!(n,77);decode_segment(&buf[..n],&mut out).unwrap();assert_eq!(w,out);
 }
}

/// Direct reference dot over a serialized segment, without dense reconstruction.
pub fn segment_dot(src:&[u8],x:&[f64])->Option<f64>{
    use crate::mxfp4::gguf_block_dot;
    if src.len()<HEADER{return None;}
    let n=u32::from_le_bytes(src[1..5].try_into().ok()?) as usize;
    let k=u32::from_le_bytes(src[5..9].try_into().ok()?) as usize;
    if n==0 || x.len()!=n.checked_mul(32)? || x.iter().any(|v|!v.is_finite()){return None;}
    let mut sum=0.0;
    match src[0]{
        0=>{
            if k!=0 || src.len()!=HEADER.checked_add(n.checked_mul(17)?)?{return None;}
            for (b,v) in src[HEADER..].chunks_exact(17).zip(x.chunks_exact(32)){sum+=gguf_block_dot(b,v)?;}
        }
        1=>{
            if k>n || src.len()!=HEADER.checked_add(adaptive_size(k,n)?)?{return None;}
            let end=HEADER.checked_add(k.checked_mul(16)?)?;
            let stride=index_width(k)?+1;
            for (r,v) in src[end..].chunks_exact(stride).zip(x.chunks_exact(32)){
                let r=unpack_ref(r,k)?;
                let p=HEADER+r.basis as usize*16;
                let mut b=[0u8;17];b[0]=r.scale;b[1..].copy_from_slice(&src[p..p+16]);
                sum+=gguf_block_dot(&b,v)?;
            }
        }
        _=>return None
    }
    Some(sum)
}
#[cfg(test)]
mod direct_tests{
 use super::*;
 #[test] fn direct_matches_raw(){
 let mut w=[0u8;68];for (i,b) in w.chunks_exact_mut(17).enumerate(){b[0]=126+i as u8;b[1]=0x21;}
 let mut bases=[[0;16];4];let mut refs=core::array::from_fn::<_,4,_>(|_|BlockRef{basis:0,scale:0});let mut slots=[0;8];let mut buf=[0;77];
 let x=core::array::from_fn::<_,128,_>(|i|i as f64-64.0);
 for raw in [false,true]{
 if raw{for (i,b) in w.chunks_exact_mut(17).enumerate(){b[2]=i as u8;}}
 let n=encode_segment(&w,&mut bases,&mut refs,&mut slots,&mut buf).unwrap();
 assert_eq!(buf[0],if raw{0}else{1});
 let expected=w.chunks_exact(17).zip(x.chunks_exact(32)).map(|(b,v)|crate::mxfp4::gguf_block_dot(b,v).unwrap()).sum::<f64>();
 assert_eq!(segment_dot(&buf[..n],&x),Some(expected));
 assert!(segment_dot(&buf[..n-1],&x).is_none());
 }
 }
}

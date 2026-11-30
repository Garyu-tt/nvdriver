//! Userspace reference for GGUF MXFP4 blocks: scale byte then 16 packed bytes.
//! GGML layout pairs element i with i+16, unlike R03 interleaved nibbles.
pub const BLOCK_BYTES: usize = 17;
const M: [i8;16]=[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12];
pub fn gguf_block_dot(block: &[u8], x: &[f64]) -> Option<f64> {
    if block.len()!=17 || x.len()!=32 || block[0]==255 || x.iter().any(|v| !v.is_finite()) {return None;}
    let mut sum=0.0;
    for i in 0..16 {
        let b=block[i+1];
        sum+=M[(b&15) as usize] as f64*x[i]+M[(b>>4) as usize] as f64*x[i+16];
    }
    // Construct exact binary scale 2^(E8M0-128) without libm.
    let scale=f64::from_bits(((block[0] as u64+895)<<52) as u64);
    Some(sum*scale)
}
pub fn gguf_to_r03(block:&[u8], packed:&mut [u8;16])->Option<u8>{
    if block.len()!=17 || block[0]==255 {return None;}
    for i in 0..8 {
        let a=block[1+2*i];let b=block[2+2*i];
        packed[i]=(a&15)|((b&15)<<4);
        packed[i+8]=(a>>4)|(b&240);
    }
    Some(block[0])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn layout(){
        let mut b=[0u8;17];b[0]=127;b[1]=0x21;
        let mut x=[0.0;32];x[0]=2.0;x[16]=3.0;
        assert_eq!(gguf_block_dot(&b,&x),Some(4.0));
        let mut p=[0;16];assert_eq!(gguf_to_r03(&b,&mut p),Some(127));
        assert_eq!(p[0],1);assert_eq!(p[8],2);
    }
}

/// Reference matrix-vector product over contiguous GGUF MXFP4 rows.
/// No dense weight buffer. Validate all input before modifying output.
pub fn gguf_gemv(weights: &[u8], rows: usize, cols: usize, x: &[f64], out: &mut [f64]) -> Option<()> {
    if rows == 0 || cols == 0 || cols % 32 != 0 || x.len() != cols || out.len() != rows { return None; }
    let stride = (cols / 32).checked_mul(BLOCK_BYTES)?;
    if weights.len() != rows.checked_mul(stride)? || x.iter().any(|v| !v.is_finite()) || weights.chunks_exact(17).any(|b| b[0] == 255) { return None; }
    for (row, y) in weights.chunks_exact(stride).zip(out.iter_mut()) {
        let mut sum = 0.0;
        for (block, input) in row.chunks_exact(17).zip(x.chunks_exact(32)) {
            sum += gguf_block_dot(block, input)?;
        }
        *y = sum;
    }
    Some(())
}
#[cfg(test)]
mod matrix_tests {
    use super::*;
    #[test] fn two_rows_two_blocks() {
        let mut w = [0u8;68];
        for b in w.chunks_exact_mut(17) { b[0]=127; b[1]=0x11; }
        let x=[1.0;64]; let mut y=[0.0;2];
        assert_eq!(gguf_gemv(&w,2,64,&x,&mut y),Some(()));
        assert_eq!(y,[2.0,2.0]);
        w[51]=255;
        assert_eq!(gguf_gemv(&w,2,64,&x,&mut y),None);
        assert_eq!(y,[2.0,2.0]);
    }
}

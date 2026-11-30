//! Experimental ZipBurger R02 header reader; not wired into the driver.
#![no_std]
pub const MAX_ELEMENTS: usize = 2_097_152;
#[derive(Debug, PartialEq, Eq)]
pub enum Error { Header, Bounds, Length }
#[derive(Debug, PartialEq, Eq)]
pub struct Header { pub graph: bool, pub rows: usize, pub cols: usize, pub roots: usize, pub original: usize }
pub fn header(b: &[u8]) -> Result<Header, Error> {
    if b.len() < 56 { return Err(Error::Header); }
    let graph = match &b[..4] { b"ZBG2" => true, b"ZBR2" => false, _ => return Err(Error::Header) };
    let u32at = |i: usize| u32::from_le_bytes([b[i],b[i+1],b[i+2],b[i+3]]) as usize;
    let (rows,cols,roots)=(u32at(4),u32at(8),u32at(12));
    let original64=u64::from_le_bytes([b[16],b[17],b[18],b[19],b[20],b[21],b[22],b[23]]);
    let n=rows.checked_mul(cols).ok_or(Error::Bounds)?;
    if rows==0 || cols==0 || rows>65535 || cols>65535 || n>MAX_ELEMENTS || roots>128 || roots>rows || (!graph && roots!=0) || original64==0 || original64>n as u64 { return Err(Error::Bounds); }
    if b.len()>MAX_ELEMENTS*5 || b.len()<56+roots*cols || (!graph && b.len()!=56+n) { return Err(Error::Length); }
    Ok(Header{graph,rows,cols,roots,original:original64 as usize})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn raw() {
        let mut b=[0u8;57]; b[..4].copy_from_slice(b"ZBR2"); b[4]=1;b[8]=1;b[16]=1;
        assert_eq!(header(&b).unwrap().original,1);
        assert_eq!(header(&b[..56]),Err(Error::Length));
        b[12]=1; assert_eq!(header(&b),Err(Error::Bounds));
    }
    #[test] fn short(){assert_eq!(header(b"ZBG2"),Err(Error::Header));}
}

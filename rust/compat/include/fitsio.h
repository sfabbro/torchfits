/* The part of CFITSIO's interface that torchfits uses, for the library in this folder, which holds no CFITSIO.
 *
 * Names, numbers and types are those of CFITSIO 4.7.0, so that code written for it compiles without a change. What each
 * function does is in CFITSIO's own guide, and README.md says where this library differs.
 */
#ifndef TORCHFITS_FITSIO_H
#define TORCHFITS_FITSIO_H

#include <limits.h>
#include <stddef.h>

typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;

#define FLEN_FILENAME 1025 /* max length of a filename  */
#define FLEN_KEYWORD   75  /* max length of a keyword (HIERARCH convention) */
#define FLEN_CARD      81  /* length of a FITS header card */
#define FLEN_VALUE     71  /* max length of a keyword value string */
#define FLEN_COMMENT   73  /* max length of a keyword comment string */
#define FLEN_ERRMSG    81  /* max length of a FITSIO error message */
#define FLEN_STATUS    31  /* max length of a FITSIO status text string */

#define TBIT          1  /* codes for FITS table data types */
#define TBYTE        11
#define TSBYTE       12
#define TLOGICAL     14
#define TSTRING      16
#define TUSHORT      20
#define TSHORT       21
#define TUINT        30
#define TINT         31
#define TULONG       40
#define TLONG        41
#define TINT32BIT    41  /* used when returning datatype of a column */
#define TFLOAT       42
#define TULONGLONG   80
#define TLONGLONG    81
#define TDOUBLE      82
#define TCOMPLEX     83
#define TDBLCOMPLEX 163

#define BYTE_IMG      8  /* BITPIX code values for FITS image types */
#define SHORT_IMG    16
#define LONG_IMG     32
#define LONGLONG_IMG 64
#define FLOAT_IMG   -32
#define DOUBLE_IMG  -64
                         /* The following 2 codes are not true FITS         */
                         /* datatypes; these codes are only used internally */
                         /* within cfitsio to make it easier for users      */
                         /* to deal with unsigned integers.                 */
#define SBYTE_IMG     10
#define USHORT_IMG    20
#define ULONG_IMG     40
#define ULONGLONG_IMG 80

#define IMAGE_HDU  0  /* Primary Array or IMAGE HDU */
#define ASCII_TBL  1  /* ASCII table HDU  */
#define BINARY_TBL 2  /* Binary table HDU */
#define ANY_HDU   -1  /* matches any HDU type */

#define READONLY  0    /* options when opening a file */
#define READWRITE 1

/* compression algorithm codes */
#define NO_DITHER -1
#define SUBTRACTIVE_DITHER_1 1
#define SUBTRACTIVE_DITHER_2 2
#define MAX_COMPRESS_DIM     6
#define RICE_1      11
#define GZIP_1      21
#define GZIP_2      22
#define PLIO_1      31
#define HCOMPRESS_1 41
#define BZIP2_1     51  /* not publicly supported; only for test purposes */
#define NOCOMPRESS  -1  /* the same as 0: a plain image */

#define CASESEN   1   /* do case-sensitive string match */
#define CASEINSEN 0   /* do case-insensitive string match */

/* A column of a table, or the pixels of an image: column 1 are its parameters, which nearly no file has, and column 2
 * its pixels. */
typedef struct {
    char ttype[70];   /* its name */
    LONGLONG tbcol;   /* its first byte in a row */
    int tdatatype;    /* its type, negative when it holds arrays of variable length */
    LONGLONG trepeat; /* its number of elements */
    double tscale;
    double tzero;
    LONGLONG tnull; /* the stored value of missing integers */
    char strnull[20];
    char tform[10];
    long twidth; /* bytes of a string or of a field in an ASCII table */
} tcolumn;

/* An open file. Handles that write to the same one share this. The library brings it up to date with every call, and
 * nobody else changes anything here, except that who moves a heap adds to heapstart. */
typedef struct {
    int writemode;          /* READONLY or READWRITE */
    LONGLONG logfilesize;   /* with everything that was written, also what is not on disk yet */
    int curhdu;             /* the HDU that all members below describe, counted from 0 */
    int maxhdu;             /* the last HDU whose place is known */
    const LONGLONG *headstart; /* where HDUs start, up to the one after maxhdu */
    LONGLONG headend;       /* where the card END is */
    LONGLONG datastart;     /* where the data start, or -1 as long as the header can still grow */
    int hdutype;            /* IMAGE_HDU, ASCII_TBL or BINARY_TBL */
    int tfield;
    const tcolumn *tableptr;
    LONGLONG origrows; /* what NAXIS2 says */
    LONGLONG numrows;  /* what it will say when the HDU is closed */
    LONGLONG rowlength;
    LONGLONG heapstart; /* counted from datastart */
    LONGLONG heapsize;
    /* the rest is for tile-compressed images */
    int compressimg; /* whether it is one */
    int zbitpix;
    int zndim;
    long znaxis[MAX_COMPRESS_DIM];
    long tilesize[MAX_COMPRESS_DIM];
    int cn_compressed; /* numbers of columns, 0 or less when there is none */
    int cn_uncompressed;
    int cn_gzip_data;
    int cn_zscale;
    int cn_zzero;
    int cn_zblank;
    int zblank; /* what missing pixels are stored as, if that is not a column */
    double cn_bscale;
    double cn_bzero;
} FITSfile;

/* What the caller holds. HDUposition is the HDU of this handle, counted from 0. */
typedef struct {
    int HDUposition;
    FITSfile *Fptr;
} fitsfile;

/* The status codes that the library returns. */

#define OVERFLOW_ERR      -11  /* overflow during datatype conversion */
#define FILE_NOT_OPENED   104  /* could not open the named file */
#define FILE_NOT_CREATED  105  /* could not create the named file */
#define WRITE_ERROR       106  /* error writing to FITS file */
#define END_OF_FILE       107  /* tried to move past end of file */
#define READ_ERROR        108  /* error reading from FITS file */
#define FILE_NOT_CLOSED   110  /* could not close the file */
#define READONLY_FILE     112  /* Cannot write to readonly file */
#define MEMORY_ALLOCATION 113  /* Could not allocate memory */
#define BAD_FILEPTR       114  /* invalid fitsfile pointer */
#define NULL_INPUT_PTR    115  /* NULL input pointer to routine */
#define NO_MATCHING_DRIVER 124 /* matching driver is not registered */
#define URL_PARSE_ERROR   125  /* failed to parse input file URL */

#define KEY_NO_EXIST      202  /* keyword not found in header */
#define KEY_OUT_BOUNDS    203  /* keyword record number is out of bounds */
#define VALUE_UNDEFINED   204  /* keyword value field is blank */
#define NO_QUOTE          205  /* string is missing the closing quote */
#define BAD_INDEX_KEY     206  /* illegal indexed keyword name */
#define BAD_KEYCHAR       207  /* illegal character in keyword name or card */
#define BAD_ORDER         208  /* required keywords out of order */
#define NOT_POS_INT       209  /* keyword value is not a positive integer */
#define NO_END            210  /* couldn't find END keyword */
#define BAD_BITPIX        211  /* illegal BITPIX keyword value*/
#define BAD_NAXIS         212  /* illegal NAXIS keyword value */
#define BAD_NAXES         213  /* illegal NAXISn keyword value */
#define BAD_PCOUNT        214  /* illegal PCOUNT keyword value */
#define BAD_GCOUNT        215  /* illegal GCOUNT keyword value */
#define BAD_TFIELDS       216  /* illegal TFIELDS keyword value */
#define NEG_ROWS          218  /* negative number of rows in table */
#define COL_NOT_FOUND     219  /* column with this name not found in table */
#define BAD_SIMPLE        220  /* illegal value of SIMPLE keyword  */
#define NO_SIMPLE         221  /* Primary array doesn't start with SIMPLE */
#define NO_BITPIX         222  /* Second keyword not BITPIX */
#define NO_NAXIS          223  /* Third keyword not NAXIS */
#define NO_NAXES          224  /* Couldn't find all the NAXISn keywords */
#define NO_XTENSION       225  /* HDU doesn't start with XTENSION keyword */
#define NO_PCOUNT         228  /* couldn't find PCOUNT keyword */
#define NO_GCOUNT         229  /* couldn't find GCOUNT keyword */
#define NO_TFIELDS        230  /* couldn't find TFIELDS keyword */
#define NO_TBCOL          231  /* couldn't find TBCOLn keyword */
#define NO_TFORM          232  /* couldn't find TFORMn keyword */
#define NOT_IMAGE         233  /* the CHDU is not an IMAGE extension */
#define BAD_TBCOL         234  /* TBCOLn keyword value < 0 or > rowlength */
#define NOT_TABLE         235  /* the CHDU is not a table */
#define COL_TOO_WIDE      236  /* column is too wide to fit in table */
#define COL_NOT_UNIQUE    237  /* more than 1 column name matches template */
#define BAD_ROW_WIDTH     241  /* sum of column widths not = NAXIS1 */
#define UNKNOWN_REC       252  /* unrecognizable FITS record */
#define BAD_TFORM         261  /* illegal TFORM format code */
#define BAD_TFORM_DTYPE   262  /* unrecognizable TFORM datatype code */
#define BAD_HEAP_PTR      264  /* invalid BINTABLE heap address */

#define BAD_HDU_NUM       301  /* HDU number < 1 or > MAXHDU */
#define BAD_COL_NUM       302  /* column number < 1 or > tfields */
#define NEG_FILE_POS      304  /* tried to move before beginning of file  */
#define NEG_BYTES         306  /* tried to read or write negative bytes */
#define BAD_ROW_NUM       307  /* illegal starting row number in table */
#define BAD_ELEM_NUM      308  /* illegal starting element number in vector */
#define NOT_ASCII_COL     309  /* this is not an ASCII string column */
#define NOT_LOGICAL_COL   310  /* this is not a logical datatype column */
#define BAD_ATABLE_FORMAT 311  /* ASCII table column has wrong format */
#define BAD_BTABLE_FORMAT 312  /* Binary table column has wrong format */
#define NO_NULL           314  /* null value has not been defined */
#define NOT_VARI_LEN      317  /* this is not a variable length column */
#define BAD_DIMEN         320  /* illegal number of dimensions in array */
#define BAD_PIX_NUM       321  /* first pixel number greater than last pixel */
#define ZERO_SCALE        322  /* illegal BSCALE or TSCALn keyword = 0 */
#define BAD_OPTION        347  /* illegal option */

#define BAD_F2C           402  /* bad float to formatted string conversion */
#define BAD_INTKEY        403  /* can't interprete keyword value as integer */
#define BAD_LOGICALKEY    404  /* can't interprete keyword value as logical */
#define BAD_FLOATKEY      405  /* can't interprete keyword value as float */
#define BAD_DOUBLEKEY     406  /* can't interprete keyword value as double */
#define BAD_C2I           407  /* bad formatted string to int conversion */
#define BAD_C2F           408  /* bad formatted string to float conversion */
#define BAD_C2D           409  /* bad formatted string to double conversion */
#define BAD_DATATYPE      410  /* bad keyword datatype code */
#define NUM_OVERFLOW      412  /* overflow during datatype conversion */
#define DATA_COMPRESSION_ERR 413  /* error in imcompress routines */
#define DATA_DECOMPRESSION_ERR 414 /* error in imcompress routines */

/* ---- functions, first under their short names ---- */

/* The library has a name of its own for each. Another CFITSIO in the same process has the names without the prefix, and
 * would get calls that are meant for this library, or the other way round. */
#define ffdkopn torchfits_ffdkopn
#define ffopentest torchfits_ffopentest
#define ffdkinit torchfits_ffdkinit
#define ffinit torchfits_ffinit
#define ffflnm torchfits_ffflnm
#define ffflus torchfits_ffflus
#define ffflsh torchfits_ffflsh
#define ffclos torchfits_ffclos
#define fffree torchfits_fffree
#define fits_get_diskfile_fd torchfits_fits_get_diskfile_fd
#define fits_get_memory torchfits_fits_get_memory
#define fits_set_hdu_starts torchfits_fits_set_hdu_starts
#define ffgerr torchfits_ffgerr
#define ffpmsg torchfits_ffpmsg
#define ffgmsg torchfits_ffgmsg
#define ffcmsg torchfits_ffcmsg
#define ffpmrk torchfits_ffpmrk
#define ffcmrk torchfits_ffcmrk
#define ffthdu torchfits_ffthdu
#define ffghdn torchfits_ffghdn
#define ffghdt torchfits_ffghdt
#define ffmahd torchfits_ffmahd
#define ffmnhd torchfits_ffmnhd
#define ffghadll torchfits_ffghadll
#define ffrdef torchfits_ffrdef
#define ffhdef torchfits_ffhdef
#define ffiblk torchfits_ffiblk
#define ffshft torchfits_ffshft
#define ffmbyt torchfits_ffmbyt
#define ffgbyt torchfits_ffgbyt
#define ffpbyt torchfits_ffpbyt
#define ffkeyn torchfits_ffkeyn
#define ffmkky torchfits_ffmkky
#define ffpsvc torchfits_ffpsvc
#define ffdtyp torchfits_ffdtyp
#define ffc2dd torchfits_ffc2dd
#define ffbnfm torchfits_ffbnfm
#define ffasfm torchfits_ffasfm
#define ffghsp torchfits_ffghsp
#define ffgrec torchfits_ffgrec
#define ffgkey torchfits_ffgkey
#define ffgky torchfits_ffgky
#define ffgkys torchfits_ffgkys
#define ffgkyn torchfits_ffgkyn
#define ffhdr2str torchfits_ffhdr2str
#define ffprec torchfits_ffprec
#define ffucrd torchfits_ffucrd
#define ffpky torchfits_ffpky
#define ffuky torchfits_ffuky
#define ffpkyd torchfits_ffpkyd
#define ffukyd torchfits_ffukyd
#define ffpkym torchfits_ffpkym
#define ffukym torchfits_ffukym
#define ffpkyu torchfits_ffpkyu
#define ffukyu torchfits_ffukyu
#define ffpkls torchfits_ffpkls
#define ffukls torchfits_ffukls
#define ffpcom torchfits_ffpcom
#define ffphis torchfits_ffphis
#define ffmkyj torchfits_ffmkyj
#define ffmkys torchfits_ffmkys
#define ffdkey torchfits_ffdkey
#define ffgidt torchfits_ffgidt
#define ffgidm torchfits_ffgidm
#define ffgisz torchfits_ffgisz
#define ffgiprll torchfits_ffgiprll
#define ffcrim torchfits_ffcrim
#define ffpscl torchfits_ffpscl
#define fits_write_pixels torchfits_fits_write_pixels
#define fits_is_compressed_image torchfits_fits_is_compressed_image
#define fits_set_compression_type torchfits_fits_set_compression_type
#define fits_set_tile_dim torchfits_fits_set_tile_dim
#define fits_set_quantize_level torchfits_fits_set_quantize_level
#define fits_set_quantize_method torchfits_fits_set_quantize_method
#define fits_set_dither_seed torchfits_fits_set_dither_seed
#define ffcrtb torchfits_ffcrtb
#define ffgnrw torchfits_ffgnrw
#define ffgncl torchfits_ffgncl
#define ffgtcl torchfits_ffgtcl
#define ffgtclll torchfits_ffgtclll
#define ffeqty torchfits_ffeqty
#define ffgacl torchfits_ffgacl
#define ffgcno torchfits_ffgcno
#define fftscl torchfits_fftscl
#define ffgtbb torchfits_ffgtbb
#define ffptbb torchfits_ffptbb
#define ffgdessll torchfits_ffgdessll
#define ffpcl torchfits_ffpcl
#define ffpcn torchfits_ffpcn
#define ffpclu torchfits_ffpclu
#define ffirow torchfits_ffirow
#define ffdrow torchfits_ffdrow
#define ffdcol torchfits_ffdcol
#define fffstri2 torchfits_fffstri2
#define fffstrint torchfits_fffstrint
#define fffstri8 torchfits_fffstri8
#define ffcsum torchfits_ffcsum
#define ffpcks torchfits_ffpcks
#define ffupck torchfits_ffupck

#ifdef __cplusplus
extern "C" {
#endif

/* Files. */
int ffdkopn(fitsfile **fptr, const char *filename, int iomode, int *status);
int ffopentest(int soname, fitsfile **fptr, const char *filename, int iomode, int *status);
int ffdkinit(fitsfile **fptr, const char *filename, int *status);
int ffinit(fitsfile **fptr, const char *filename, int *status);
int ffflnm(fitsfile *fptr, char *filename, int *status);
int ffflus(fitsfile *fptr, int *status);
int ffflsh(fitsfile *fptr, int clearbuf, int *status);
/* Nothing can be done with a file after this. A closed one is an error (114) for every function, and for this one too,
 * until the program has closed 1,000 others. */
int ffclos(fitsfile *fptr, int *status);
int fffree(void *value, int *status);
int fits_get_diskfile_fd(fitsfile *fptr); /* -1 when it is in memory */
/* The bytes of a file in memory, until it is written to or closed. NULL when it is on disk. */
const unsigned char *fits_get_memory(fitsfile *fptr, LONGLONG *size);
/* What an earlier handle on the same file found out: its headstart, from entry 0 to maxhdu + 1. The new handle then
 * moves to any of these HDUs without reading the headers in between. */
int fits_set_hdu_starts(fitsfile *fptr, const LONGLONG *headstart, int count, int *status);

/* Errors. Every thread has its own stack of messages. */
void ffgerr(int status, char *errtext);
void ffpmsg(const char *err_message);
int ffgmsg(char *err_message);
void ffcmsg(void);
void ffpmrk(void);
void ffcmrk(void);

/* HDUs and bytes. */
#define REPORT_EOF 0 /* for ffmbyt: a place behind the end of the file is an error */
#define IGNORE_EOF 1
int ffthdu(fitsfile *fptr, int *nhdu, int *status);
int ffghdn(fitsfile *fptr, int *chdunum);
int ffghdt(fitsfile *fptr, int *exttype, int *status);
int ffmahd(fitsfile *fptr, int hdunum, int *exttype, int *status);
int ffmnhd(fitsfile *fptr, int exttype, char *hduname, int hduvers, int *status);
int ffghadll(fitsfile *fptr, LONGLONG *headstart, LONGLONG *datastart, LONGLONG *dataend, int *status);
int ffrdef(fitsfile *fptr, int *status);
int ffhdef(fitsfile *fptr, int morekeys, int *status);
int ffiblk(fitsfile *fptr, long nblock, int headdata, int *status);
int ffshft(fitsfile *fptr, LONGLONG firstbyte, LONGLONG nbytes, LONGLONG nshift, int *status);
int ffmbyt(fitsfile *fptr, LONGLONG bytpos, int ignore_err, int *status);
int ffgbyt(fitsfile *fptr, LONGLONG nbytes, void *buffer, int *status);
int ffpbyt(fitsfile *fptr, LONGLONG nbytes, void *buffer, int *status);

/* Cards and formats, without a file. */
int ffkeyn(const char *keyroot, int value, char *keyname, int *status);
int ffmkky(const char *keyname, char *keyval, const char *comm, char *card, int *status);
int ffpsvc(char *card, char *value, char *comm, int *status);
int ffdtyp(const char *cval, char *dtype, int *status);
int ffc2dd(const char *cval, double *dval, int *status);
int ffbnfm(char *tform, int *datacode, long *repeat, long *width, int *status);
int ffasfm(char *tform, int *datacode, long *width, int *decim, int *status);

/* Reading headers. */
int ffghsp(fitsfile *fptr, int *nexist, int *nmore, int *status);
int ffgrec(fitsfile *fptr, int nrec, char *card, int *status);
int ffgkey(fitsfile *fptr, const char *keyname, char *keyval, char *comm, int *status);
int ffgky(fitsfile *fptr, int datatype, const char *keyname, void *value, char *comm, int *status);
int ffgkys(fitsfile *fptr, const char *keyname, char *value, char *comm, int *status);
int ffgkyn(fitsfile *fptr, int nkey, char *keyname, char *keyval, char *comm, int *status);
int ffhdr2str(fitsfile *fptr, int exclude_comm, char **exclist, int nexc, char **header, int *nkeys, int *status);

/* Writing headers. */
int ffprec(fitsfile *fptr, const char *card, int *status);
int ffucrd(fitsfile *fptr, const char *keyname, const char *card, int *status);
int ffpky(fitsfile *fptr, int datatype, const char *keyname, void *value, const char *comm, int *status);
int ffuky(fitsfile *fptr, int datatype, const char *keyname, void *value, const char *comm, int *status);
int ffpkyd(fitsfile *fptr, const char *keyname, double value, int decim, const char *comm, int *status);
int ffukyd(fitsfile *fptr, const char *keyname, double value, int decim, const char *comm, int *status);
int ffpkym(fitsfile *fptr, const char *keyname, double *value, int decim, const char *comm, int *status);
int ffukym(fitsfile *fptr, const char *keyname, double *value, int decim, const char *comm, int *status);
int ffpkyu(fitsfile *fptr, const char *keyname, const char *comm, int *status);
int ffukyu(fitsfile *fptr, const char *keyname, const char *comm, int *status);
int ffpkls(fitsfile *fptr, const char *keyname, const char *value, const char *comm, int *status);
int ffukls(fitsfile *fptr, const char *keyname, const char *value, const char *comm, int *status);
int ffpcom(fitsfile *fptr, const char *comm, int *status);
int ffphis(fitsfile *fptr, const char *history, int *status);
int ffmkyj(fitsfile *fptr, const char *keyname, LONGLONG value, const char *comm, int *status);
int ffmkys(fitsfile *fptr, const char *keyname, const char *value, const char *comm, int *status);
int ffdkey(fitsfile *fptr, const char *keyname, int *status);

/* Images. */
int ffgidt(fitsfile *fptr, int *imgtype, int *status);
int ffgidm(fitsfile *fptr, int *naxis, int *status);
int ffgisz(fitsfile *fptr, int nlen, long *naxes, int *status);
int ffgiprll(fitsfile *fptr, int maxaxis, int *imgtype, int *naxis, LONGLONG *naxes, int *status);
int ffcrim(fitsfile *fptr, int bitpix, int naxis, long *naxes, int *status);
int ffpscl(fitsfile *fptr, double scale, double zeroval, int *status);
/* Called with the number of tiles that will be written, and then with 0 and the number of those that have been. It must
 * not use the file that is being written. Functions that get this file return 1 (a program error) there and do nothing,
 * and the file stays open. Other files are no problem, unless another thread waits for this one while it holds them. */
typedef void (*fits_progress)(void *context, LONGLONG planned, LONGLONG done);
/* Write pixels of the current image, which begin with number `firstelem`, counted from 1, on up to `threads` threads. A
   compressed image takes only pixels of its own type, and only whole rows of tiles, one behind the other, right after it
   was created. NaN is a missing pixel there. `progress` can be NULL, and hears about compressed images only. It can run on
   any thread, but never on two at once. */
int fits_write_pixels(fitsfile *fptr, int datatype, LONGLONG firstelem, LONGLONG nelem, const void *array, int threads,
                      fits_progress progress, void *context, int *status);
int fits_is_compressed_image(fitsfile *fptr, int *status);
int fits_set_compression_type(fitsfile *fptr, int ctype, int *status);
int fits_set_tile_dim(fitsfile *fptr, int ndim, long *dims, int *status);
int fits_set_quantize_level(fitsfile *fptr, float qlevel, int *status);
int fits_set_quantize_method(fitsfile *fptr, int method, int *status);
int fits_set_dither_seed(fitsfile *fptr, int seed, int *status);

/* Tables. */
int ffcrtb(fitsfile *fptr, int tbltype, LONGLONG naxis2, int tfields, char **ttype, char **tform, char **tunit,
           const char *extname, int *status);
int ffgnrw(fitsfile *fptr, long *nrows, int *status);
int ffgncl(fitsfile *fptr, int *ncols, int *status);
int ffgtcl(fitsfile *fptr, int colnum, int *typecode, long *repeat, long *width, int *status);
int ffgtclll(fitsfile *fptr, int colnum, int *typecode, LONGLONG *repeat, LONGLONG *width, int *status);
int ffeqty(fitsfile *fptr, int colnum, int *typecode, long *repeat, long *width, int *status);
int ffgacl(fitsfile *fptr, int colnum, char *ttype, long *tbcol, char *tunit, char *tform, double *tscal, double *tzero,
           char *tnull, char *tdisp, int *status);
int ffgcno(fitsfile *fptr, int casesen, char *templt, int *colnum, int *status);
int fftscl(fitsfile *fptr, int colnum, double scale, double zeroval, int *status);
int ffgtbb(fitsfile *fptr, LONGLONG firstrow, LONGLONG firstchar, LONGLONG nchars, unsigned char *values, int *status);
int ffptbb(fitsfile *fptr, LONGLONG firstrow, LONGLONG firstchar, LONGLONG nchars, unsigned char *values, int *status);
int ffgdessll(fitsfile *fptr, int colnum, LONGLONG firstrow, LONGLONG nrows, LONGLONG *length, LONGLONG *heapaddr,
              int *status);
int ffpcl(fitsfile *fptr, int datatype, int colnum, LONGLONG firstrow, LONGLONG firstelem, LONGLONG nelem, void *array,
          int *status);
int ffpcn(fitsfile *fptr, int datatype, int colnum, LONGLONG firstrow, LONGLONG firstelem, LONGLONG nelem, void *array,
          void *nulval, int *status);
int ffpclu(fitsfile *fptr, int colnum, LONGLONG firstrow, LONGLONG firstelem, LONGLONG nelem, int *status);
int ffirow(fitsfile *fptr, LONGLONG firstrow, LONGLONG nrows, int *status);
int ffdrow(fitsfile *fptr, LONGLONG firstrow, LONGLONG nrows, int *status);
int ffdcol(fitsfile *fptr, int numcol, int *status);

/* Numbers. */
int fffstri2(char *input, long ntodo, double scale, double zero, long twidth, double power, int nullcheck, char *snull,
             short nullval, char *nullarray, int *anynull, short *output, int *status);
int fffstrint(char *input, long ntodo, double scale, double zero, long twidth, double power, int nullcheck, char *snull,
              int nullval, char *nullarray, int *anynull, int *output, int *status);
int fffstri8(char *input, long ntodo, double scale, double zero, long twidth, double power, int nullcheck, char *snull,
             LONGLONG nullval, char *nullarray, int *anynull, LONGLONG *output, int *status);

/* Checksums. */
int ffcsum(fitsfile *fptr, long nrec, unsigned long *sum, int *status);
int ffpcks(fitsfile *fptr, int *status);
int ffupck(fitsfile *fptr, int *status);

#ifdef __cplusplus
}
#endif

/* ---- and the long names, which programs use ---- */

#define CFITSIO_SONAME 10
#define fits_open_file(A, B, C, D) ffopentest(CFITSIO_SONAME, A, B, C, D)
#define fits_open_diskfile ffdkopn
#define fits_create_file ffinit
#define fits_create_diskfile ffdkinit
#define fits_flush_file ffflus
#define fits_flush_buffer ffflsh
#define fits_close_file ffclos
#define fits_file_name ffflnm
#define fits_get_errstatus ffgerr
#define fits_write_errmsg ffpmsg
#define fits_write_errmark ffpmrk
#define fits_read_errmsg ffgmsg
#define fits_clear_errmsg ffcmsg
#define fits_clear_errmark ffcmrk
#define fits_make_keyn ffkeyn
#define fits_make_key ffmkky
#define fits_get_keytype ffdtyp
#define fits_parse_value ffpsvc
#define fits_ascii_tform ffasfm
#define fits_binary_tform ffbnfm
#define fits_write_record ffprec
#define fits_write_key ffpky
#define fits_write_comment ffpcom
#define fits_write_history ffphis
#define fits_write_key_longstr ffpkls
#define fits_write_key_null ffpkyu
#define fits_write_key_dbl ffpkyd
#define fits_write_key_dblcmp ffpkym
#define fits_get_hdrspace ffghsp
#define fits_read_record ffgrec
#define fits_read_keyn ffgkyn
#define fits_read_key ffgky
#define fits_read_keyword ffgkey
#define fits_read_key_str ffgkys
#define fits_free_memory fffree
#define fits_hdr2str ffhdr2str
#define fits_update_card ffucrd
#define fits_update_key ffuky
#define fits_update_key_null ffukyu
#define fits_update_key_longstr ffukls
#define fits_update_key_dbl ffukyd
#define fits_update_key_dblcmp ffukym
#define fits_modify_key_str ffmkys
#define fits_modify_key_lng ffmkyj
#define fits_delete_key ffdkey
#define fits_get_hdu_num ffghdn
#define fits_get_hdu_type ffghdt
#define fits_get_hduaddrll ffghadll
#define fits_get_img_paramll ffgiprll
#define fits_get_img_type ffgidt
#define fits_get_img_dim ffgidm
#define fits_get_img_size ffgisz
#define fits_movabs_hdu ffmahd
#define fits_movnam_hdu ffmnhd
#define fits_get_num_hdus ffthdu
#define fits_create_img ffcrim
#define fits_create_tbl ffcrtb
#define fits_set_hdustruc ffrdef
#define fits_set_hdrsize ffhdef
#define fits_write_chksum ffpcks
#define fits_update_chksum ffupck
#define fits_set_bscale ffpscl
#define fits_set_tscale fftscl
#define fits_get_colnum ffgcno
#define fits_get_coltype ffgtcl
#define fits_get_coltypell ffgtclll
#define fits_get_eqcoltype ffeqty
#define fits_get_num_rows ffgnrw
#define fits_get_num_cols ffgncl
#define fits_get_acolparms ffgacl
#define fits_read_descriptsll ffgdessll
#define fits_read_tblbytes ffgtbb
#define fits_write_col ffpcl
#define fits_write_col_null ffpclu
#define fits_write_colnull ffpcn
#define fits_write_tblbytes ffptbb
#define fits_insert_rows ffirow
#define fits_delete_rows ffdrow
#define fits_delete_col ffdcol

#endif
